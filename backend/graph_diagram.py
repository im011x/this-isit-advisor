"""판별 과정을 Mermaid 그림으로 만든다 (graph_diagram.py).

- 실행 경로: LangGraph의 get_graph().draw_mermaid() 결과에 한글 이름과 '이번 질문이 지나간 길'을 덧입힌다.
- 판정 과정: 질문 → 찾은 용어 → 기준 → IT/IS 확인 → 판정을 기준표 값으로 그린다.
그림은 텍스트로만 만들고 화면(Streamlit)에서 그린다. 외부 서비스(mermaid.ink 등)로 내용을 보내지 않는다.
"""

from __future__ import annotations

import re
from typing import Any

from advisor_common import one_line

# 그림에 넣을 짧은 이름 (NODE_LABELS는 길어서 그림이 작아진다)
ROUTER_LABELS = {
    "intent_router": "의도·맥락 확인",
    "plan_actions": "실행 조건 점검",
    "execute_actions": "작업별 처리",
}
SHORT_LABELS = {
    "analyze_query": "질문 분석",
    "term_lookup": "용어 사전 조회",
    "clarify": "되묻기",
    "faq_answer": "FAQ 답변",
    "tool_calc": "금액 계산",
    "basic_query": "원본 질문 검색",
    "multi_query": "질문 확장",
    "hyde": "가상 기준문 생성",
    "retrieval": "근거 검색",
    "post_processing": "중복·점수 정리",
    "reranking": "재순위",
    "context_compression": "근거 압축",
    "verify_evidence": "근거 검증·판정",
    "generate_answer": "답변 생성",
    "grey_hold": "보류 안내",
    "show_result": "결과 정리",
}
_VISITED = "fill:#1F3A5F,stroke:#1F3A5F,color:#FFFFFF"
_SKIPPED = "fill:#F3F4F6,stroke:#D0D5DD,color:#667085"
_RESULT_STYLE = {
    "IT": "fill:#2563EB,stroke:#1D4ED8,color:#FFFFFF",
    "IS": "fill:#15803D,stroke:#166534,color:#FFFFFF",
    "NOT": "fill:#B42318,stroke:#912018,color:#FFFFFF",
    "SPLIT": "fill:#7C3AED,stroke:#6D28D9,color:#FFFFFF",
}
_RESULT_DEFAULT = "fill:#667085,stroke:#475467,color:#FFFFFF"
_YN_TEXT = {"Y": "예", "N": "아니오", "P": "조건 확인"}
MAX_CRITERIA = 4


def _text(value: Any, limit: int = 40) -> str:
    """사용자 입력을 그림 문법으로 해석하지 않도록 특수문자를 Mermaid 문자 코드로 바꾼다."""
    flat = one_line(value, limit)
    return re.sub(r"[^\w\s가-힣.,·?!%+~:/()-]", lambda m: f"#{ord(m.group())};", flat)


def execution_diagram(graph: Any, visited: list[str]) -> str:
    """LangGraph 실행 경로. visited는 실제로 실행된 노드 순서이며, LangGraph가 없으면 빈 문자열."""
    if not hasattr(graph, "get_graph"):
        return ""
    drawable = graph.get_graph()
    source = drawable.draw_mermaid()
    source = source.replace("([<p>__start__</p>])", '(["시작"])').replace("([<p>__end__</p>])", '(["끝"])')
    labels = ROUTER_LABELS if "intent_router" in drawable.nodes else SHORT_LABELS
    for node, label in labels.items():
        source = source.replace(f"\t{node}({node})", f'\t{node}("{label}")')

    path = ["__start__", *visited, "__end__"]
    walked = set(zip(path, path[1:]))
    # 연결선 번호는 원본에 적힌 순서를 따른다
    links = re.findall(r"^\t(\w+) (?:-->|-\.->) (\w+);$", source, re.MULTILINE)
    on = [str(i) for i, link in enumerate(links) if link in walked]
    skipped = [n for n in labels if n in drawable.nodes and n not in visited]

    lines = [source.rstrip(), f"\tclassDef visited {_VISITED}", f"\tclassDef skipped {_SKIPPED}"]
    if visited:
        lines.append(f"\tclass {','.join(dict.fromkeys(visited))} visited")
    if skipped:
        lines.append(f"\tclass {','.join(skipped)} skipped")
    if on:
        lines.append(f"\tlinkStyle {','.join(on)} stroke:#1F3A5F,stroke-width:3px")
    return "\n".join(lines) + "\n"


def judgment_diagram(payload: dict[str, Any]) -> str:
    """이번 질문의 판정 과정. 기준 후보가 없으면(되묻기·제도 질문 등) 빈 문자열."""
    trace = payload.get("trace") or {}
    candidates = trace.get("candidates") or []
    if not candidates:
        return ""
    how = "비슷한 용어로 추정" if trace.get("semantic") else "기준표 확인" if trace.get("account") else "용어 사전"
    judgment = payload.get("judgment", "GREY")
    lines = ["graph TD", f'\tQ(["{_text(payload.get("question"), 60)}"])']
    for i, cand in enumerate(candidates[:MAX_CRITERIA]):
        terms = ", ".join(dict.fromkeys(cand.get("terms") or []))
        it_text, is_text = (_YN_TEXT.get(str(cand.get(k) or "").upper(), "-") for k in ("it_judgment", "is_judgment"))
        lines += [
            f'\tT{i}["{how}<br/>{_text(terms)}"]',
            f'\tC{i}["{_text(cand.get("criterion_id"))}<br/>{_text(cand.get("criterion_name"))}"]',
            f'\tY{i}["IT 해당: {it_text}<br/>IS 해당: {is_text}"]',
            f"\tQ --> T{i} --> C{i} --> Y{i} --> R",
        ]
    if len(candidates) > MAX_CRITERIA:
        lines += [f'\tM["그 밖의 기준 {len(candidates) - MAX_CRITERIA}개"]', "\tQ --> M --> R"]
    lines += [f'\tR(["판정: {_text(judgment)}"])', f"\tstyle R {_RESULT_STYLE.get(judgment, _RESULT_DEFAULT)}"]
    return "\n".join(lines) + "\n"


def add_diagrams(payload: dict[str, Any], graph: Any, visited: list[str]) -> dict[str, Any]:
    """응답 trace에 그림 원본을 넣는다. 그림 오류가 답변을 막지 않게 한다."""
    try:
        diagrams = {"execution": execution_diagram(graph, visited), "judgment": judgment_diagram(payload)}
    except Exception:
        diagrams = {"execution": "", "judgment": ""}
    from path_view import execution_svg, judgment_svg, LABELS
    views = []
    for entry in payload["trace"].pop("action_paths", []) or [{"path": [], "decision": payload}]:
        path = [*visited, *entry["path"]]
        if not path:
            continue
        try:
            views.append({"intent": entry.get("intent"), "status": entry.get("status"), "nodes": path,
                          "steps": [LABELS[n] for n in path], "execution": execution_svg(path),
                          "judgment": judgment_svg(entry.get("decision", {})),
                          "step_details": entry.get("step_details") or payload["trace"].get("step_details") or {}})
        except (KeyError, ValueError, TypeError, IndexError):
            continue
    diagrams["views"] = views
    payload["trace"]["diagrams"] = diagrams
    return payload
