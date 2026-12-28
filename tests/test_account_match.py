"""제외 계정과목 판정과 '뜻이 다른 단어' 매칭 테스트."""

from __future__ import annotations

import unittest
from unittest import mock

import advisor_test_env  # noqa: F401  (환경 고정이 먼저)
from account_match import find_account_match, is_account_name
from advisor_common import final_payload
from graph_rag import build_graph, new_state
from rag_store import get_store


class TestAccountMatch(unittest.TestCase):
    def test_excluded_accounts(self) -> None:
        cases = {
            "회의비": "EX-004", "잡비": "EX-004", "급여는 IT 투자인가요?": "EX-002",
            "금융비용": "EX-003", "구축물": "EX-001", "출장비는 IT 투자액에 포함되나요?": "EX-004",
        }
        for question, cid in cases.items():
            with self.subTest(question=question):
                self.assertEqual((find_account_match(get_store(), question) or {}).get("criterion_id"), cid)

    def test_not_applied(self) -> None:
        # IT 기준의 계정, 계정명이 일부로만 들어간 품목, 제외 용어로 탈락한 기준
        for question in ("지급수수료", "소모품비", "통신비는 IT 투자인가요?", "급여 시스템 구축비", "건물 출입통제", "맥북"):
            with self.subTest(question=question):
                self.assertIsNone(find_account_match(get_store(), question))
        self.assertIsNone(find_account_match(get_store(), "회의비", {"EX-004"}))

    def test_account_name_never_uses_similar_terms(self) -> None:
        self.assertTrue(is_account_name(get_store(), "지급수수료는 IT 투자인가요?"))
        self.assertFalse(is_account_name(get_store(), "맥북"))
        with mock.patch("graph_rag.find_semantic_match") as semantic:
            p = final_payload(build_graph().invoke(new_state("지급수수료")), 0.1)
        semantic.assert_not_called()
        self.assertEqual(p["judgment"], "GREY")

    def test_graph_answers_not_with_notice(self) -> None:
        for question in ("회의비", "잡비", "급여는 IT 투자인가요?"):
            with self.subTest(question=question):
                p = final_payload(build_graph().invoke(new_state(question)), 0.1)
                self.assertEqual(p["judgment"], "NOT")
                self.assertIn("계정과목 기준 판정", p["answer"])
                self.assertTrue(p["evidence_codes"])


class TestDifferentWords(unittest.TestCase):
    def terms(self, text: str) -> set[str]:
        return {t["term"] for t in get_store().lookup_terms(text)}

    def test_longer_word_is_not_the_term(self) -> None:
        for text, term in (("마이크로소프트 365", "마이크"), ("서버 모니터링 서비스", "모니터"), ("보안 경비 용역", "보안경")):
            with self.subTest(text=text):
                self.assertNotIn(term, self.terms(text))

    def test_real_term_is_kept(self) -> None:
        for text, term in (("회의실 마이크", "마이크"), ("모니터 구입비", "모니터"), ("모니터링용 모니터", "모니터"), ("보안경 구입", "보안경")):
            with self.subTest(text=text):
                self.assertIn(term, self.terms(text))

    def test_word_boundary_comes_from_morphemes(self) -> None:
        # 예외 목록에 없는 단어도 형태소 경계로 걸러진다
        self.assertNotIn("개발 교육", self.terms("인재개발 교육"))
        for text, term in (("서버룸 공사비", "서버룸 공사"), ("카카오티비용", "카카오티"), ("보안경비용", "보안경")):
            with self.subTest(text=text):
                self.assertIn(term, self.terms(text))
        self.assertNotIn("보안경", self.terms("보안경비"))

    def test_fallback_without_morpheme_analyzer(self) -> None:
        with mock.patch("build_db.term_matcher.morphemes", return_value=None):
            self.assertNotIn("마이크", self.terms("마이크로소프트 365"))
            self.assertIn("모니터", self.terms("모니터 구입비"))


if __name__ == "__main__":
    unittest.main()
