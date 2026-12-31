"""Only synthetic data, bounded arithmetic and explicit simulations."""
import operator
import re
from decimal import Decimal

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
NUMBER = r"-?\d{1,12}(?:\.\d{1,6})?"
EXPR = re.compile(rf"\s*({NUMBER})\s*([+*/-])\s*({NUMBER})(?:\s*계산해\s*줘)?[?]?")
LEDGER = "시연용 가상 전표"
APPROVE = "모의 조회 허용"
CANCEL = "취소"


def calculate(q):
    match = EXPR.fullmatch(q)
    if not match:
        return "needs_input", "두 수와 연산자 하나로 입력해 주세요. 예시 120 / 3"
    left, op, right = match.groups()
    a, b = Decimal(left), Decimal(right)
    if op == "/" and not b:
        return "blocked", "0으로 나눌 수 없습니다."
    return "done", f"{left} {op} {right} = {OPS[op](a, b):f}"


def handle(code, q, dialogue, preset, granted=False):
    from graph_rag import new_state, tool_calc_node

    def choose(prompt, options):
        entry = dialogue.ask("parameter", prompt, [*options, "질문 수정"], q=q, preset=preset, code=code, parameters=options)
        return "needs_input", prompt, entry

    if code == "C":
        status, text = calculate(q)
        if status == "needs_input":
            return choose("어떤 연산을 할까요?", {"더하기": "+", "빼기": "-", "곱하기": "*", "나누기": "/"})
        return status, text, None
    if code == "L":
        if "실험" in q or "실제" in q:
            return "blocked", "시연용 가상 전표만 사용할 수 있습니다.", None
        if not any(k in q for k in ("방화벽", "보안", "서버", "에어컨", "CCTV", "회선", "교육", "클라우드", "전체")):
            return choose("어떤 지출을 집계할까요?", {k: f"{q} / {k}" for k in ("방화벽", "서버", "교육", "회선", "클라우드", "전체")})
        if granted:
            return "done", tool_calc_node(new_state(q))["answer"], None
        prompt, option = f"‘{q}’에 사용할 장부를 선택해 주세요.", LEDGER
    else:
        if code == "W" and not re.search(r"[가-힣A-Za-z]{2,}(?:시|군|구|도|읍|면|동|리)(?:의|에서)?\s", q):
            return choose("어느 지역의 날씨를 확인할까요?", {k: f"{k} {q}" for k in ("서울시", "부산시", "대전시", "제주시")})
        if code == "F" and not re.search(r"달러|유로|엔화|위안|원화|[A-Z]{3}", q):
            return choose("어떤 통화의 환율을 확인할까요?", {k: f"{k} {q}" for k in ("USD", "EUR", "JPY", "CNY")})
        if granted:
            value = "맑음, 20°C" if code == "W" else "기준 통화 1단위당 1,000원"
            return "simulated", f"모의 응답 · {value} (가상 예시이며 실제 조회하지 않았습니다.)", None
        prompt, option = f"‘{q}’에 대한 모의 조회를 허용할까요? 실제 외부 전송은 없습니다.", APPROVE
    pending = dialogue.ask("tool", prompt, [option, CANCEL], q=q, code=code, preset=preset)
    return "waiting", prompt, pending
