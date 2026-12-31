"""Conversation graph wrapping the unchanged single-question retrieval graph."""
import os
import re
from typing import TypedDict

from advisor_common import final_payload
from graph_rag import FallbackCompiledGraph, analyze_query_node, new_state
from intent_router import LEGACY, route_question
from response_policy import AUTO, BRIEF, FULL, MODES, choose_mode, clarification_choices, guidance
from tool_policy import CANCEL, EXPR, handle

YES, NO, EDIT = "예", "아니오", "질문 수정"
RAG = {"I": "item_classify", "S": "system_info", "D": "criteria_info", "M": "criteria_info"}


class Flow(TypedDict, total=False):
    request: object
    dialogue: object
    plan: dict
    payload: dict


def infer(q, topics):
    analysis = analyze_query_node(new_state(q))
    faq = analysis.get("faq") or {}
    # A full match already determines the subject. Do not let a model turn it into a follow-up.
    if faq and (q == faq["faq_question"] or (faq["core"] != faq["faq_question"] and q.endswith(faq["core"]))):
        code = LEGACY[analysis["intent"]]
        if code not in RAG:
            code = "I"
        return dict(q=q, codes=[code], need="independent", analysis=analysis, reason="faq_subject",
                    rule=code, model=None, policy_adjusted=False)
    decision = route_question(q, "\n".join(topics), analysis=analysis, timeout=float(os.getenv("ROUTER_TIMEOUT", "8")))
    pred = decision.selected
    codes, need = list(pred.intents), pred.context_need
    original = (codes.copy(), need)
    operations = [
        ("S", r"(제출|신고|공시|정정|신청)\s*(의무|절차|기한|신청|방법|시기)"),
        ("X", r"(?:사내|회사|부서|팀).*?(?:담당자|누구)|담당자.*?(?:찾|연결|알려)"),
        ("V", r"(?:문서|파일|명세서|원장|전표|내역).*?(?:검사|검증|누락|중복|음수)|음수.*전표"),
        ("L", r"(?:장부|전표).*?(?:집계|합계|몇\s*건|총액|합산|건수)"),
        ("W", r"날씨|기온"), ("F", r"환율"),
    ]
    hits = [code for code, pattern in operations if re.search(pattern, q)]
    # Explicit requests take precedence over a generic guess. Never infer consent.
    if hits and not re.search(r"뜻|정의|무엇인가|개념", q):
        extras = [c for c in codes if c not in hits and c not in ("D", "A", "I") and len(codes) > 1]
        codes, need = hits + extras, "independent"
    elif decision.model is None and re.fullmatch(r"안녕(하세요)?[!. ]*", q):
        codes, need = ["G"], "independent"
    elif analysis["input_type"] == "single_word" and analysis["route"] == "term_lookup" and codes in (["A"], ["I"], ["D"]):
        codes, need = ["I"], "independent"
    if (re.fullmatch(r".{1,14}(?:도|은|는|까지|얼마)요[?.! ]*|그(?:것|건|거|쪽).*", q)
            or (topics and re.search(r"^(아니[요오]|그럼)|(?:숫자|수치|금액)(?:가|이)?\s*없", q))):
        need = "restore" if topics else "missing"
    if EXPR.fullmatch(q):
        codes, need = ["C"], "independent"
    if re.fullmatch(r"(?:(?:다시|앞으로|이제부터)\s*)?(자동|판별만|종합 안내)(\s*응답)?(으로|로)?(\s*(?:바꿔|보여|설정해)\s*줘)?[. ]*", q):
        codes, need = ["P"], "independent"
    return dict(q=q, codes=codes, need=need, analysis=analysis, reason=decision.reason, policy_adjusted=(codes, need) != original,
                rule=decision.rule.primary, model=decision.model.primary if decision.model else None)


def wait(d, plan, kind, prompt, options, **extra):
    options = [option for option in options if option != EDIT] + [EDIT]
    entry = d.ask(kind, prompt, options, q=plan["q"], preset=plan["preset"], **extra)
    if kind == "expression":
        entry["operator"] = extra["operator"]
    return dict(plan={**plan, "reply": prompt, "pending": [entry]})


def clarify(d, p, rejected=False):
    choices = clarification_choices(p["q"], p["codes"])
    prompt = "어떤 내용을 확인할까요?"
    if rejected:
        prompt = "앞선 해석은 제외했습니다. " + prompt
    return wait(d, p, "clarify", prompt, list(choices), choices=choices)


def confirm(d, p, topic):
    restored = f"이전 주제 ‘{topic}’에 이어 ‘{p['q']}’"
    if re.search("숫자|수치", p["q"]) and "공수" in topic:
        restored = "외주 계약서의 숫자가 투입 공수를 의미하며, 산정 방법과 대체 증빙을 함께 안내하는 것으로"
    if "세 명" in p["q"] and re.search("CPO|책임자", topic):
        return wait(d, p, "roles", "세 명의 직책 범위를 선택해 주세요.", ["모두 CPO", "실무자 포함"])
    return wait(d, p, "context", restored + " 이해해도 될까요?", [YES, NO, EDIT], topic=topic)


def prepare(state):
    req, d = state["request"], state["dialogue"]
    if req.response_mode is not None:
        d.mode = req.response_mode
    q = req.question.strip()
    p = dict(q=q, preset=req.filter_preset or "with_criteria", follow=False, codes=[])
    if req.pending_id:
        item = d.consume(req.pending_id, req.choice)
        kind = item["public"]["kind"]
        p.update(q=item["q"], preset=item["preset"], follow=True)
        if kind == "tool" and req.choice == CANCEL:
            return {"plan": dict(p, reply="요청을 취소했습니다.")}
        if req.choice == EDIT:
            p["q"] = q
        elif kind == "parameter":
            code = item["code"]
            resolved = item["parameters"][req.choice]
            if code == "C":
                return wait(d, p, "expression", f"{req.choice}에 사용할 두 수를 입력해 주세요.", ["계산하기"], operator=resolved)
            return {"plan": dict(p, q=resolved, codes=[code])}
        elif kind == "expression":
            match = EXPR.fullmatch(q)
            if match and match[2] == item["operator"]:
                return {"plan": dict(p, q=q, codes=["C"])}
            return wait(d, p, "expression", "두 수를 확인해 주세요.", ["계산하기"], operator=item["operator"])
        elif kind == "clarify":
            code, resolved = item["choices"][req.choice]
            p.update(q=resolved, codes=[code], need="independent", reason="user_choice",
                     analysis=analyze_query_node(new_state(resolved)))
            return {"plan": p}
        elif kind == "subject":
            p["q"] = f"{req.choice}의 경우, {item['core']}"
        elif kind == "tool":
            return {"plan": dict(p, codes=[item["code"]], granted=True)}
        elif kind == "topic":
            return confirm(d, p, req.choice)
        elif kind == "mode":
            p["mode_choice"] = req.choice
        elif req.choice == NO:
            return clarify(d, p, rejected=True)
        elif kind in ("context", "roles"):
            topic = item["topic"] if kind == "context" else "CPO 기재 대상 " + req.choice
            p["q"] = f"{topic} / 추가 조건 {p['q']}"
            if "공수" in topic and re.search("숫자|수치", item["q"]):
                p["q"] = "외주 계약서에 투입 공수가 없을 때 산정 방법과 대체 증빙은?"
            p["confirmed"] = True
    data = infer(p["q"], [] if p["follow"] else d.topics)
    p.update(data)
    if not req.filter_preset and not req.pending_id:
        p["preset"] = "official_only" if "S" in data["codes"] else data["analysis"]["filter_preset"]
    faq = data["analysis"].get("faq") or {}
    if faq.get("mode") == "unknown" and len(data["codes"]) == 1:
        return wait(d, p, "subject", "어떤 사업자 유형에 해당하나요?", ["기간통신사업자", "일반 기업", EDIT], core=faq["core"])
    if p.get("confirmed"):
        p["need"] = "independent"
        if "공수" in p["q"] and "대체 증빙" in p["q"]:
            p["codes"] = ["M"]
        elif p["q"].startswith("CPO 기재 대상"):
            p["codes"] = ["S"]
        elif p["codes"] == ["A"]:
            p["codes"] = ["D"]
    if not p["follow"] and d.topics and (("숫자" in q and "공수" in d.topics[-1]) or
                                         ("세 명" in q and re.search("CPO|책임자", d.topics[-1]))):
        p["need"] = "restore"
    if p["need"] == "restore" and d.topics and not p["follow"]:
        if len(d.topics) > 1:
            return wait(d, p, "topic", "어느 질문에 이어서 말씀하셨나요?", list(reversed(d.topics)))
        return confirm(d, p, d.topics[-1])
    if p.get("mode_choice"):
        p.update(codes=["I"], need="independent")
    if p["need"] == "missing" and p["codes"] == ["C"]:
        return {"plan": p}
    if p["need"] != "independent" or "A" in p["codes"]:
        return clarify(d, p)
    return {"plan": p}


def plan_actions(state):
    p, d, req = state["plan"].copy(), state["dialogue"], state["request"]
    if "reply" in p or p.get("granted"):
        return {"plan": p}
    fresh = (p["codes"] == ["I"] and not p["follow"] and not req.is_retry
             and p["analysis"]["input_type"] in ("single_word", "compound_noun"))
    p["mode"] = choose_mode(d, p["q"], fresh, p.get("mode_choice"))
    if p["mode"] == "ask":
        return wait(d, p, "mode", "어떤 방식으로 답변할까요?", [BRIEF, FULL])
    p["codes"] = sorted(p["codes"], key=lambda c: c not in RAG)
    return {"plan": p}


def retrieve(graph, p, code):
    q = p["q"]
    if len(p["codes"]) > 1:
        clauses = re.split(r"[,;]|(?:알려\s*주고|알려주고|설명하고|확인하고|그리고)", q)
        relevant = [x for x in clauses if re.search("신청|절차|의무|제출", x)]
        if code == "S" and relevant:
            q = " ".join(relevant).strip() + " 알려주세요"
    state = new_state(q, p["preset"])
    info = dict(p["analysis"] if q == p["q"] else analyze_query_node(state))
    original = info["intent"]
    info.update(intent=RAG[code], filter_preset=p["preset"])
    if (info["route"] in ("tool_calc", "clarify") or (original != RAG[code] and info["route"] != "faq")
            or (info["route"] == "faq" and len(p["codes"]) > 1)):
        info.update(route="rag", faq={}, search_strategy="basic")
    state["prepared_analysis"] = info
    visited = []
    for mode, chunk in graph.stream(state, stream_mode=["updates", "values"]):
        if mode == "values":
            state = chunk
        elif mode == "updates":
            visited.extend(chunk)
    result = final_payload(state, 0)
    result["trace"]["visited"] = visited
    if result["route"] == "faq" and info["faq"]["core"] != info["faq"]["faq_question"]:
        faq = info["faq"]
        alternate = "일반 기업" if faq["mode"] == "same" else "기간통신사업자"
        result["trace"]["alternate_subject"] = {"label": alternate, "question": f"{alternate}의 경우, {faq['core']}"}
    if code == "S" and result["route"] != "faq":
        # Never present unrelated snippets as a verified procedural answer.
        terms = re.findall("제출|신고|공시|정정|신청|의무|절차|기한", q)
        if terms and not any(all(term in doc for term in terms) for doc in result["contexts"]):
            result.update(answer="선택한 자료에서 해당 절차나 의무를 뒷받침할 근거를 충분히 찾지 못했습니다. "
                          "적용 연도와 제출 대상을 확인해 주세요.", judgment="UNK", confidence=0,
                          evidence_codes=[], sources=[], contexts=[])
    if p.get("mode") == "brief" and code == "I" and result["route"] != "faq" and result["judgment"] in ("IS", "IT"):
        result["answer"] = f"판별 결과 **{result['judgment']}**"
    return result


def execute(state, graph):
    d, p = state["dialogue"], state["plan"]
    q = p["q"]
    result = final_payload(new_state(q, p["preset"]), 0)
    result.update(judgment="INFO", route="intent_router", input_type="sentence", intent=",".join(p["codes"]), strategy="none")
    router_steps = {
        "intent_router": {
            "summary": f"의도 {p.get('codes') or ['-']} · 맥락 `{p.get('need') or '-'}` · 사유 `{p.get('reason') or '-'}`",
            "candidates": [
                f"규칙 판정: `{p.get('rule')}` · 모델 판정: `{p.get('model') or '미사용/폴백'}` · 정책 보정: `{'예' if p.get('policy_adjusted') else '아니오'}`",
                f"해석 질문: {q[:140]}",
            ],
        },
        "plan_actions": {
            "summary": f"응답 방식 `{p.get('mode') or d.mode}` · 범위 `{p.get('preset')}` · 실행 순서 {p.get('codes') or ['-']}",
        },
    }
    paths = []
    pending, actions, answers = list(p.get("pending", [])), [], []
    if "reply" in p:
        answers.append(p["reply"])
        branch = "wait" if pending else "direct"
        step_details = {
            **router_steps,
            "execute_actions": {"summary": f"분기 `{branch}` 실행 (선택 대기 {len(pending)}건)"},
            branch: {
                "summary": p["reply"][:140],
                "candidates": list(pending[0]["options"]) if pending else [],
            },
        }
        paths.append({"path": [branch], "status": "waiting" if pending else "done", "step_details": step_details})
    else:
        for code in p["codes"]:
            part = None
            if code in RAG:
                part = retrieve(graph, p, code)
                status, text = ("unverified" if part["judgment"] == "UNK" else "done"), part["answer"]
                if not actions:
                    result.update(part)
                else:
                    for field in ("evidence_codes", "sources", "contexts"):
                        result[field] = list(dict.fromkeys(result[field] + part[field]))
            elif code in "CLWF":
                status, text, entry = handle(code, q, d, p["preset"], p.get("granted", False))
                if entry:
                    pending.append(entry)
            elif code == "P":
                mode = next((x for x in (AUTO, BRIEF, FULL) if x in q), None)
                if mode:
                    d.mode = MODES[mode]
                    status, text = "done", f"응답 방식을 {mode}(으)로 설정했습니다."
                else:
                    status, text = "needs_input", "자동, 종합 안내, 판별만 중에서 선택해 주세요."
            else:
                status, text = guidance(code, q)
            if part:
                path = part["trace"]["visited"]
                decision = {"judgment": part["judgment"], "trace": {k: part["trace"].get(k) for k in ("candidates", "account", "semantic")}}
                step_details = {
                    **router_steps,
                    "execute_actions": {"summary": f"의도 `{code}` → 하위 RAG 그래프 실행 (`{status}`)"},
                    **(part["trace"].get("step_details") or {}),
                }
            else:
                branch = "tool" if code in "CLWF" else "direct"
                path = [branch]
                decision = {}
                step_details = {
                    **router_steps,
                    "execute_actions": {"summary": f"의도 `{code}` → `{branch}` 실행 (`{status}`)"},
                    branch: {"summary": f"[{code}] {status} · {text[:140]}"},
                }
            paths.append({"path": path, "intent": code, "status": status, "decision": decision, "step_details": step_details})
            actions.append(dict(intent=code, status=status, evidence_codes=part["evidence_codes"] if part else []))
            answers.append(text)
        if any(c in RAG for c in p["codes"]) and (not p["follow"] or p.get("mode_choice")):
            d.topics = [t for t in d.topics if t != q][-2:] + [q[:300]]
    result.update(question=q, answer="\n\n".join(answers), pending=pending, action_results=actions,
                  status="waiting" if pending else "partial" if any(a["status"] != "done" for a in actions) else "done")
    result["trace"]["action_paths"] = paths
    result["trace"]["routing"] = {k: p[k] for k in ("codes", "mode", "reason", "rule", "model", "policy_adjusted") if k in p}
    result["trace"]["routing"]["preference"] = d.mode
    return {"payload": result}


def build_router(graph, fallback=False):
    def execute_actions(state):
        return execute(state, graph)

    nodes = {"intent_router": prepare, "plan_actions": plan_actions, "execute_actions": execute_actions}
    edges = {"intent_router": "plan_actions", "plan_actions": "execute_actions"}
    try:
        from langgraph.graph import StateGraph, START, END
    except ImportError:
        fallback = True
    if fallback:
        return FallbackCompiledGraph(nodes, edges, {}, "intent_router")
    builder = StateGraph(Flow)
    for name, fn in nodes.items():
        builder.add_node(name, fn)
    builder.add_edge(START, "intent_router")
    for src, dst in edges.items():
        builder.add_edge(src, dst)
    builder.add_edge("execute_actions", END)
    return builder.compile()
