"""FAQ 사례집과 같은 질문인지, 질문의 주체(사업자 유형)도 같은지 확인한다 (faq_match.py).

- 같은 질문·같은 주체   : FAQ 원문으로 답한다 (mode=same)
- 같은 질문·다른 주체   : FAQ를 그대로 적용할 수 없어 로컬 LLM이 공식 근거로 추정한다 (mode=other)
- 같은 질문·주체 미기재 : 주체에 따라 답이 달라지므로 되묻는다 (mode=unknown)
주체를 한정하지 않은 FAQ는 누가 물어도 같은 답이므로 항상 same이다.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

MIN_RATIO = 0.88
_TELECOM = r"(?:기간)?통신사(?:업자)?"
_NOT_TELECOM_RE = re.compile(_TELECOM + r"(?:가|이)?\s*(?:아닌|아니)")
_TELECOM_RE = re.compile(_TELECOM)
_GENERAL_RE = re.compile(r"일반\s*(?:기업|사업자|회사|법인|업체)")
_SELF_RE = re.compile(r"^(?:당사|자사|저희|우리|회사|기업|사업자)(?:\s*(?:회사|기업))?$")
# "일반 기업의 경우, …" / "은행은 …"처럼 문장 앞에 오는 주체
_SUBJECT_END_RE = re.compile(r"(?:의\s*경우(?:에는|에도|에|는|도)?|인\s*경우(?:에는|에도|에|는|도)?|은|는|이|가)\s*,?\s+")
MAX_SUBJECT_LEN = 30


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", text.lower())


def _covers(text: str, other_norm: str) -> bool:
    """단어 첫 두 글자가 모두 상대 문장에 있는지 본다. '로봇은…'과 '드론은…'처럼 품목만 다른 문장을 걸러낸다."""
    return all(_norm(tok)[:2] in other_norm for tok in text.split())


def same_question(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return SequenceMatcher(None, na, nb, autojunk=False).ratio() >= MIN_RATIO and _covers(a, nb) and _covers(b, na)


def split_faq(text: str) -> tuple[str, str]:
    """'Q5. 질문 A. 답변' 형식의 FAQ 원문을 질문과 답변으로 나눈다."""
    parts = re.split(r"(?:^|\s)A\.\s", text, maxsplit=1)
    question = re.sub(r"^\s*Q\d+\.\s*", "", parts[0])
    return " ".join(question.split()), parts[1].strip() if len(parts) > 1 else ""


def subject_of(text: str) -> str:
    """telecom(기간통신사업자) | general(그 밖의 사업자를 명시) | ''(알 수 없음)"""
    if _NOT_TELECOM_RE.search(text) or _GENERAL_RE.search(text):
        return "general"
    return "telecom" if _TELECOM_RE.search(text) else ""


def _subject_splits(question: str) -> list[tuple[str, str]]:
    """(주체, 나머지) 후보를 앞에서부터 모두 만든다. '기간통신사업자가 아닌 일반 기업의 경우'처럼 조사가 여러 번 나올 수 있다."""
    return [
        (question[:m.start()].strip(), question[m.end():].strip())
        for m in _SUBJECT_END_RE.finditer(question)
        if 0 < m.start() <= MAX_SUBJECT_LEN
    ]


def find_faq_match(store: Any, question: str) -> dict[str, Any] | None:
    question = " ".join(question.split())
    splits = _subject_splits(question)
    for chunk_id, rec in store.index.chunks.items():
        if rec.get("doc_type") != "faq":
            continue
        faq_question, faq_answer = split_faq(rec["text"])
        if not faq_answer:
            continue
        found = {"evd_code": chunk_id, "faq_question": faq_question, "faq_answer": faq_answer}
        faq_prefix, faq_core = (_subject_splits(faq_question) or [("", faq_question)])[0]
        if subject_of(faq_prefix) != "telecom":
            if same_question(question, faq_question):
                return {**found, "mode": "same", "subject": "", "core": faq_question}
            continue
        # 주체가 한정된 FAQ: 주체를 뺀 본문이 같은지 보고, 주체는 따로 비교한다
        if same_question(question, faq_core):
            return {**found, "mode": "unknown", "subject": "", "core": faq_core}
        prefix = next((p for p, rest in splits if same_question(rest, faq_core)), "")
        if prefix:
            subject = subject_of(prefix)
            if subject == "telecom":
                mode = "same"
            elif not subject and _SELF_RE.match(prefix):
                mode = "unknown"
            else:
                mode = "other"
            return {**found, "mode": mode, "subject": prefix, "core": faq_core}
    return None


def format_faq_answer(answer: str) -> str:
    """PDF 줄바꿈을 이어 붙이고 번호·기호가 있는 줄만 새 줄로 둔다."""
    lines: list[str] = []
    for line in (ln.strip() for ln in answer.splitlines()):
        if not line:
            continue
        if lines and not re.match(r"^(\d+\)|[-※▸•*·①-⑳]|\(\S+\))", line):
            lines[-1] += " " + line
        else:
            lines.append(line)
    return "\n>\n".join(f"> {line}" for line in lines)
