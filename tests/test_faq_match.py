"""FAQ와 같은 질문 답변 · 질문 주체(사업자 유형) 구분 테스트."""

from __future__ import annotations

import unittest

import advisor_test_env  # noqa: F401  (환경 고정이 먼저)
from faq_conclusion import FAQ_CONCLUSIONS, NON_YESNO_FAQ_CODES, VERDICT_LABELS
from faq_match import find_faq_match, same_question, split_faq
from graph_rag import build_graph, drop_unknown_codes, new_state
from rag_store import get_store

CORE = "전용회선 구축 관련 자산 또는 임차 비용 모두 정보기술 부문 투자액에 포함되나요?"
Q5 = "EVD-FAQ-2025-Q005"


class TestFaqMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = build_graph()

    def test_every_faq_question_matches_itself_only(self) -> None:
        store = get_store()
        faqs = {cid: split_faq(c["text"])[0] for cid, c in store.index.chunks.items() if c["doc_type"] == "faq"}
        self.assertEqual(len(faqs), 120)
        for cid, question in faqs.items():
            with self.subTest(cid=cid):
                found = find_faq_match(store, question)
                self.assertEqual((found["evd_code"], found["mode"]), (cid, "same"))

    def test_different_item_is_not_same_question(self) -> None:
        self.assertFalse(same_question("드론은 정보기술 투자 자산에 해당하나요?", "로봇은 정보기술 투자 자산에 해당하나요?"))
        self.assertIsNone(find_faq_match(get_store(), "방화벽은 정보기술 투자 자산에 해당하나요?"))

    def test_subject_decides_mode(self) -> None:
        cases = [
            ("기간통신사업자의 경우, ", "same"), ("기간통신사업자의 경우 ", "same"),
            ("일반 기업의 경우, ", "other"), ("기간통신사업자가 아닌 일반 기업의 경우, ", "other"), ("은행의 경우, ", "other"),
            ("", "unknown"), ("우리 회사의 경우, ", "unknown"),
        ]
        for prefix, mode in cases:
            with self.subTest(prefix=prefix):
                found = find_faq_match(get_store(), prefix + CORE)
                self.assertEqual((found["evd_code"], found["mode"]), (Q5, mode))
        self.assertEqual(find_faq_match(get_store(), "일반 기업은 어떤 자료를 이용하여 투자액을 산정해야 하나요?")["mode"], "other")

    def test_same_subject_answers_with_faq_text(self) -> None:
        res = self.graph.invoke(new_state("기간통신사업자의 경우, " + CORE, "with_criteria"))
        self.assertEqual(res["route"], "faq")
        self.assertEqual(res["evidence_codes"], [Q5])
        self.assertIn("선로설비는 정보기술부문 투자에서 제외되고", res["answer"])
        self.assertFalse(res["needs_web_search"])

    def test_other_subject_is_marked_as_estimate_with_search_gate(self) -> None:
        res = self.graph.invoke(new_state("가나다은행의 경우, " + CORE, "with_criteria"))
        self.assertIn("사람 확인 필요", res["answer"])
        self.assertLessEqual(res["confidence"], 0.5)
        self.assertTrue(res["needs_web_search"])
        self.assertNotIn("가나다", res["web_search_draft"])

    def test_unregistered_evidence_code_is_removed(self) -> None:
        text = drop_unknown_codes(f"인정합니다 [EVD-INFOSEC-Q05]. 근거는 [{Q5}]입니다.")
        self.assertNotIn("INFOSEC", text)
        self.assertIn(f"[{Q5}]", text)

    def test_missing_subject_asks_back_and_options_resolve(self) -> None:
        res = self.graph.invoke(new_state(CORE, "with_criteria"))
        self.assertEqual(res["judgment"], "GREY")
        modes = [find_faq_match(get_store(), opt)["mode"] for opt in res["clarify_options"]]
        self.assertEqual(modes, ["same", "other"])

    def test_all_120_faqs_classified_cleanly(self) -> None:
        store = get_store()
        all_codes = {cid for cid, c in store.index.chunks.items() if c["doc_type"] == "faq"}
        self.assertEqual(len(all_codes), 120)
        self.assertTrue(set(FAQ_CONCLUSIONS).isdisjoint(NON_YESNO_FAQ_CODES))
        self.assertEqual(set(FAQ_CONCLUSIONS) | NON_YESNO_FAQ_CODES, all_codes)
        valid_judgments = {"IT", "IS", "NOT", "SPLIT", "GREY", "INFO"}
        for code, (verdict, judgment, summary) in FAQ_CONCLUSIONS.items():
            with self.subTest(code=code):
                self.assertIn(verdict, VERDICT_LABELS)
                self.assertIn(judgment, valid_judgments)
                self.assertTrue(summary.strip())

    def test_faq_yes_no_conclusions(self) -> None:
        no_res = self.graph.invoke(new_state("휴대용 무전기를 정보기술 자산으로 볼 수 있나요?", "with_criteria"))
        self.assertEqual(no_res["route"], "faq")
        self.assertEqual(no_res["judgment"], "NOT")
        self.assertIn("**결론: 아니오 (No)**", no_res["answer"])
        self.assertIn("**FAQ 원문**", no_res["answer"])

        yes_res = self.graph.invoke(new_state("회의실에서 빔 프로젝터를 사용하고 있습니다. 정보기술 자산에 해당하나요?", "with_criteria"))
        self.assertEqual(yes_res["judgment"], "IT")
        self.assertIn("**결론: 예 (Yes)**", yes_res["answer"])

        cond_res = self.graph.invoke(new_state("기간통신사업자의 경우, " + CORE, "with_criteria"))
        self.assertEqual(cond_res["judgment"], "GREY")
        self.assertIn("**결론: 조건부 (조건에 따라 예 / 아니오)**", cond_res["answer"])

        info_res = self.graph.invoke(new_state("정보보호 공시 제도 이행 시, 제출해야하는 자료는 무엇인가요?", "with_criteria"))
        self.assertEqual(info_res["judgment"], "INFO")
        self.assertNotIn("**결론:", info_res["answer"])


if __name__ == "__main__":
    unittest.main()
