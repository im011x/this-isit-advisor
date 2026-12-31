"""Offline SVG view of one recorded workflow. Only fixed labels and node IDs are rendered."""
from html import escape

from graph_diagram import SHORT_LABELS, ROUTER_LABELS

BRANCHES = {"wait": "확인 대기", "tool": "도구 처리", "direct": "직접 안내"}
LABELS = {**ROUTER_LABELS, **SHORT_LABELS, **BRANCHES}
# Keep positions fixed so two questions can be compared side by side.
CHOICES = ["clarify", "faq_answer", "tool_calc", "term_lookup", "basic_query", "multi_query", "hyde"]
POS = {
    "intent_router": (155, 98), "plan_actions": (432, 98), "execute_actions": (705, 98),
    "wait": (125, 197), "tool": (325, 197), "direct": (1080, 197), "analyze_query": (705, 197),
    **{node: (100 + 170 * i, 307) for i, node in enumerate(CHOICES)},
    "retrieval": (950, 423), "post_processing": (950, 510), "reranking": (740, 510),
    "context_compression": (740, 603), "verify_evidence": (520, 603),
    "generate_answer": (405, 705), "grey_hold": (635, 705), "show_result": (520, 806),
}
# Optional intermediate points are bends, not additional execution stages.
EDGES = {
    ("intent_router", "plan_actions"): [], ("plan_actions", "execute_actions"): [],
    **{("execute_actions", k): [(705, 147), (POS[k][0], 147)] for k in BRANCHES},
    ("execute_actions", "analyze_query"): [],
    **{("analyze_query", k): [(705, 249), (POS[k][0], 249)] for k in CHOICES},
    ("multi_query", "hyde"): [(950, 348), (1035, 348), (1035, 307)],
    ("basic_query", "retrieval"): [(780, 379), (913, 379)],
    ("multi_query", "retrieval"): [],
    ("hyde", "retrieval"): [(1120, 379), (987, 379)],
    ("term_lookup", "retrieval"): [(610, 423)],
    ("term_lookup", "verify_evidence"): [(555, 367), (520, 367)],
    ("retrieval", "post_processing"): [], ("post_processing", "reranking"): [],
    ("reranking", "context_compression"): [], ("context_compression", "verify_evidence"): [],
    ("verify_evidence", "generate_answer"): [(520, 652), (405, 652)],
    ("verify_evidence", "grey_hold"): [(520, 652), (635, 652)],
    ("generate_answer", "show_result"): [(405, 755), (520, 755)],
    ("grey_hold", "show_result"): [(635, 755), (520, 755)],
    **{(k, "show_result"): [(POS[k][0], 568), (100, 568), (100, 806)] for k in CHOICES[:3]},
}
OUTCOMES = {"IT": "IT 투자", "IS": "정보보호 투자", "NOT": "투자 제외", "SPLIT": "항목별 구분",
            "GREY": "조건 확인", "UNK": "근거 부족", "INFO": "정보 안내"}


def text(x, y, value, size=18, color="#19364a", weight=600, anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(str(value))}</text>')


def canvas(title, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 {height}" width="1220" height="{height}" '
        'font-family="Pretendard, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
        f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="#f8fafc" rx="18"/>',
        text(34, 41, title, 24, anchor="start"),
        text(1178, 39, "● 이번 경로      ┄ 미실행", 17, "#11665f", anchor="end"),
    ]


def box(x, y, label, number=None, final=False):
    active = number is not None
    bg = ("#123950" if final else "#00796f") if active else "#edf1f5"
    fg = "#ffffff" if active else "#637388"
    border = "#064d49" if active else "#cdd6e1"
    body = f'<rect x="{x-78}" y="{y-24}" width="156" height="48" rx="11" fill="{bg}" stroke="{border}"/>'
    if active:
        body += f'<circle cx="{x-59}" cy="{y}" r="13" fill="#ffdc85"/>' + text(x-59, y+5, number, 14)
    return body + text(x + (12 if active else 0), y+6, label, 15 if len(label) > 8 else 17, fg)


def clip(center, toward):
    x, y = center
    dx, dy = toward[0]-x, toward[1]-y
    scale = max(abs(dx)/78, abs(dy)/24)
    return (x+dx/scale, y+dy/scale)


def line(points, active):
    points = [pt for i, pt in enumerate(points) if not i or pt != points[i-1]]
    points[0] = clip(points[0], points[1])
    points[-1] = clip(points[-1], points[-2])
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    style = 'stroke="#008578" stroke-width="5"' if active else 'stroke="#b9c5d2" stroke-width="2" stroke-dasharray="5 5"'
    x, y = points[-1]
    a, b = points[-2]
    direction = 90 if y > b else -90 if y < b else 180 if x < a else 0
    return (f'<polyline points="{coords}" fill="none" stroke-linejoin="round" {style}/>'
            f'<path d="M0 0 L-11 -6 L-11 6 Z" transform="translate({x} {y}) rotate({direction})" '
            f'fill="{"#008578" if active else "#a6b6c7"}"/>')


def execution_svg(path):
    parts = canvas("질문 처리 경로", 858)
    walked = set(zip(path, path[1:]))
    routed = "intent_router" in path
    visible = set(POS) if routed else set(SHORT_LABELS)
    for edge, via in sorted(EDGES.items(), key=lambda pair: pair[0] in walked):
        src, dst = edge
        if src in visible and dst in visible:
            parts.append(line([POS[src], *via, POS[dst]], edge in walked))
    for node, (x, y) in POS.items():
        if node in visible:
            parts.append(box(x, y, LABELS[node], path.index(node)+1 if node in path else None, node == path[-1]))
    return "".join(parts) + "</svg>"


def judgment_svg(payload):
    trace = payload.get("trace", {})
    candidates = trace.get("candidates") or []
    outcome = payload.get("judgment")
    if not candidates or outcome not in OUTCOMES:
        return ""
    parts = canvas("판정 기준과 결과", 336 + 45 * len(candidates))
    method = "유사 용어" if trace.get("semantic") else "계정과목" if trace.get("account") else "용어 사전"
    methods = ["용어 사전", "계정과목", "유사 용어"]
    for name in sorted(methods, key=lambda m: m == method):
        x = 390 + methods.index(name)*220
        parts.append(line([(x, 90), (x, 139), (610, 139), (610, 189)], name == method))
        parts.append(box(x, 90, name, 1 if name == method else None))
    for key in sorted(OUTCOMES, key=lambda k: k == outcome):
        x = 100 + 170*list(OUTCOMES).index(key)
        parts.append(line([(610, 189), (610, 238), (x, 238), (x, 288)], key == outcome))
    parts.append(box(610, 189, "IT·IS 기준 검토", 2))
    for i, (key, label) in enumerate(OUTCOMES.items()):
        parts.append(box(100+170*i, 288, label, 3 if key == outcome else None, True))
    for i, c in enumerate(candidates):
        y = 348 + 45*i
        parts.append(text(32, y, str(c.get("criterion_id", ""))[:20], 17, "#00796f", anchor="start"))
        parts.append(text(240, y, str(c.get("criterion_name", ""))[:32], 17, anchor="start"))
        for x, field in [(900, "IT"), (1060, "IS")]:
            value = {"Y": "해당", "N": "제외", "P": "조건 확인"}.get(c.get(field.lower()+"_judgment"), "미확인")
            parts.append(text(x, y, f"{field} · {value}", 17))
    return "".join(parts) + "</svg>"
