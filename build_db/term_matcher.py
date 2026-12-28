"""Layer 1 용어 사전 매칭 · 기준 후보 결정 규칙 (term_matcher.py).

CONSUMER_GUIDE 4-1 규칙:
  - term_norm(공백 제거·영문 소문자)로 정확히 찾는다. 같은 용어가 여러 기준에 걸리면 모두 후보로 올린다.
  - polarity = "exclude"는 '그 기준에서 제외하는 용어'다 → 해당 기준을 후보에서 탈락시킨다.
최종 판정 라벨(IT/IS/NOT/GREY)은 기준의 it_judgment·is_judgment(Y/N/P)에서만 계산한다.
"""

from __future__ import annotations

import re
from typing import Any

_ASCII_TERM = re.compile(r"^[a-z0-9.\-+/&_]+$")
_HANGUL = re.compile(r"[가-힣]")
# '서버실'·'서버룸'처럼 장소를 가리키는 수식어는 항목(품목)이 아니다
LOCATION_SUFFIXES = ("실", "룸")
# 2글자 한글 용어 뒤에 올 수 있는 글자(조사·비용 접미). 그 외 한글이 붙으면 다른 단어로 본다(예: 리스→리스크 제외)
SHORT_TERM_FOLLOW = set("비료대용은는이가을를의에도와과로만등및류품값금")

# 사전 용어로 시작하지만 뜻이 다른 단어. 이 단어 안에서는 해당 용어를 찾지 않는다 (예: 마이크 ≠ 마이크로소프트)
DIFFERENT_WORDS = {
    "마이크": re.compile(r"마이크로"),
    "모니터": re.compile(r"모니터링"),
    "보안경": re.compile(r"보안\s*경비(?!용(?!역))"),
}


def _short_korean_hit(norm: str, q_low: str) -> bool:
    for m in re.finditer(re.escape(norm), q_low):
        prev = q_low[m.start() - 1] if m.start() > 0 else ""
        nxt = q_low[m.end()] if m.end() < len(q_low) else ""
        if prev and _HANGUL.match(prev):
            continue
        if nxt and _HANGUL.match(nxt) and nxt not in SHORT_TERM_FOLLOW:
            continue
        return True
    return False


def _korean_hit(norm: str, q_ns: str) -> bool:
    return any(q_ns[m.end():m.end() + 1] not in LOCATION_SUFFIXES for m in re.finditer(re.escape(norm), q_ns))


def normalize_term(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def judgment_label(it_judgment: str | None, is_judgment: str | None) -> str:
    """기준표 Y/N/P → 판정 라벨. IS는 IT의 부분집합이므로 IT=Y·IS=Y는 IS로 표기한다."""
    it_j, is_j = (it_judgment or "").upper(), (is_judgment or "").upper()
    if it_j == "Y" and is_j == "Y":
        return "IS"
    if it_j == "Y" and is_j == "N":
        return "IT"
    if it_j == "N" and is_j == "N":
        return "NOT"
    return "GREY"


def match_terms(terms: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """질문에서 사전 용어를 찾는다 (영문 약어는 단어 경계, 2글자 한글은 어절 시작, 최장일치 우선)."""
    q_low = text.lower()
    q_ns = normalize_term(text)
    hits: list[dict[str, Any]] = []
    for term in terms:
        norm = term.get("term_norm") or ""
        if not norm:
            continue
        if _ASCII_TERM.match(norm):
            if not re.search(rf"(?<![a-z0-9]){re.escape(norm)}(?![a-z0-9])", q_ns):
                continue
        elif len(norm) <= 2:
            if not _short_korean_hit(norm, q_low):
                continue
        else:
            other_word = DIFFERENT_WORDS.get(norm)
            if not _korean_hit(norm, normalize_term(other_word.sub(" | ", q_low)) if other_word else q_ns):
                continue
        hits.append(dict(term))

    norms = {h["term_norm"] for h in hits}
    hits = [h for h in hits if not any(h["term_norm"] != other and h["term_norm"] in other for other in norms)]
    hits.sort(key=lambda h: (-len(h["term_norm"]), h.get("grade") or 9, h["criterion_id"]))
    return hits


def resolve_candidates(matched: list[dict[str, Any]], criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """매칭 용어 → 기준 후보·항목별 판정·탈락 기준을 계산한다."""
    vetoed: dict[str, list[str]] = {}
    for term in matched:
        if term.get("polarity") == "exclude":
            vetoed.setdefault(term["criterion_id"], []).append(term["term"])

    items: dict[tuple[str, ...], dict[str, Any]] = {}
    term_criteria: dict[str, dict[str, Any]] = {}
    candidates: dict[str, dict[str, Any]] = {}
    for term in matched:
        if term.get("polarity") != "include" or term["criterion_id"] in vetoed:
            continue
        crit = criteria.get(term["criterion_id"])
        if not crit:
            continue
        cid = crit["criterion_id"]
        if cid not in candidates:
            candidates[cid] = {
                "criterion_id": cid,
                "criterion_name": crit.get("criterion_name"),
                "chunk_id": crit.get("chunk_id"),
                "it_judgment": crit.get("it_judgment"),
                "is_judgment": crit.get("is_judgment"),
                "label": judgment_label(crit.get("it_judgment"), crit.get("is_judgment")),
                "condition": crit.get("condition"),
                "default_it": crit.get("default_it"),
                "default_is": crit.get("default_is"),
                "note": crit.get("note"),
                "evd_codes": list(crit.get("evd_codes") or []),
                "reference_evd_codes": list(crit.get("reference_evd_codes") or []),
                "hitl_reviewer": crit.get("hitl_reviewer"),
                "terms": [],
                "grades": [],
            }
        candidates[cid]["terms"].append(term["term"])
        candidates[cid]["grades"].append(term.get("grade") or 1)
        term_criteria.setdefault(term["term_norm"], {"term": term["term"], "criteria": []})
        if cid not in term_criteria[term["term_norm"]]["criteria"]:
            term_criteria[term["term_norm"]]["criteria"].append(cid)

    # 같은 기준 집합에 걸린 용어는 한 항목으로 묶는다 (예: '보안관제'+'관제서비스' → IS-04-001 한 항목)
    for entry in term_criteria.values():
        key = tuple(sorted(entry["criteria"]))
        if key in items:
            items[key]["terms"].append(entry["term"])
        else:
            items[key] = {"term": entry["term"], "terms": [entry["term"]], "criteria": list(entry["criteria"])}

    item_list = []
    for item in items.values():
        labels = {candidates[c]["label"] for c in item["criteria"]}
        item["label"] = labels.pop() if len(labels) == 1 else "GREY"
        item["ambiguous"] = len(item["criteria"]) > 1 and item["label"] == "GREY"
        item_list.append(item)

    return {
        "items": item_list,
        "candidates": list(candidates.values()),
        "vetoed": [
            {"criterion_id": cid, "criterion_name": (criteria.get(cid) or {}).get("criterion_name"), "terms": terms}
            for cid, terms in vetoed.items()
        ],
    }
