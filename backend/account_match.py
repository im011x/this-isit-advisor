"""제외 계정과목 판정 (account_match.py).

기준표의 '계정과목' 칸은 용어 사전에 들어 있지 않아 "회의비", "급여" 같은 질문이 GREY로 남는다.
질문의 품목이 계정과목명과 정확히 같고, 그 계정을 가진 모든 기준이 IT=N·IS=N(제외)일 때만 그 기준을 돌려준다.
IT 기준의 계정과목(지급수수료, 소모품비 등)은 계정만으로 투자 여부를 정할 수 없어 다루지 않는다.
"""

from __future__ import annotations

from typing import Any

from build_db.term_matcher import judgment_label
from semantic_match import item_forms


def _account_holders(store: Any) -> dict[str, list[dict[str, Any]]]:
    holders: dict[str, list[dict[str, Any]]] = {}
    for crit in store.index.criteria.values():
        for account in crit.get("accounts") or []:
            holders.setdefault(account, []).append(crit)
    return holders


def is_account_name(store: Any, question: str) -> bool:
    """품목이 계정과목명 자체인지. 계정명은 품목이 아니므로 유사 용어로 판정하지 않는다 (예: 지급수수료 ≠ 결제대행수수료)."""
    holders = _account_holders(store)
    return any(form in holders for form in item_forms(question))


def find_account_match(store: Any, question: str, vetoed: set[str] | None = None) -> dict[str, Any] | None:
    """{account, criterion_id} 또는 None. 결과는 기준표 값에서만 나온다."""
    holders = _account_holders(store)
    for form in item_forms(question):
        crits = holders.get(form)
        if not crits:
            continue
        if any(judgment_label(c.get("it_judgment"), c.get("is_judgment")) != "NOT" for c in crits):
            return None
        # 부서·적요·동시 조건이 붙은 기준은 계정만으로 적용할 수 없다
        usable = [
            c["criterion_id"] for c in crits
            if c["criterion_id"] not in (vetoed or set())
            and not (c.get("dept_condition") or c.get("blank_memo_only") or c.get("co_conditions"))
        ]
        return {"account": form, "criterion_id": min(usable)} if usable else None
    return None
