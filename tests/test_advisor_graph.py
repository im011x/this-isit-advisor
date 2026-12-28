"""LangGraph 2단계 조건부 Edge · 기준표 기반 판정 단위 테스트 (실제 KISA_2025.2 팩 기준)."""

from __future__ import annotations

import unittest

import advisor_test_env  # noqa: F401  (환경 고정이 먼저)
from advisor_common import final_payload
from graph_rag import build_graph, classify_input_and_intent, new_state


class TestAdvisorGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = build_graph()

    def run_q(self, question: str) -> dict:
        return final_payload(self.graph.invoke(new_state(question)), 0.1)

    def test_single_word_cctv_returns_condition_table_not_forced_single(self) -> None:
        p = self.run_q("CCTV")
        self.assertEqual(p["input_type"], "single_word")
        self.assertEqual(p["judgment"], "GREY")
        self.assertIn("EVD-GDL-2025-p060-01", p["evidence_codes"])
        self.assertIn("IS-02-007", p["answer"])
        self.assertTrue(any("EX-009" in r for r in p["trace"]["rejected_alternatives"]))

    def test_single_word_with_one_criterion_follows_criteria_table(self) -> None:
        for word, judgment in (("PC", "IT"), ("PMS", "IS")):
            with self.subTest(word=word):
                p = self.run_q(word)
                self.assertEqual(p["input_type"], "single_word")
                self.assertEqual(p["judgment"], judgment)
                self.assertIn("일반적인 용도", p["answer"])

    def test_ambiguous_question_routes_to_clarify_hitl(self) -> None:
        p = self.run_q("제빙기 비용은요?")
        self.assertEqual(p["input_type"], "ambiguous")
        self.assertEqual(p["route"], "clarify")
        self.assertEqual(p["judgment"], "GREY")
        self.assertGreaterEqual(len(p["trace"]["clarify_options"]), 2)

    def test_core_capstone_questions_follow_criteria_table(self) -> None:
        cases = [
            ("서버실 항온항습기 구입비는 IT 투자액에 들어가나요?", "IT", "IT-02-005", "EVD-GDL-2025-p090-01"),
            ("CCTV 구매비는 정보보호 투자로 인정되나요?", "GREY", "IS-02-007", "EVD-GDL-2025-p060-01"),
            ("보안관제 서비스 이용료와 인터넷 회선료는 각각 어떻게 분류하나요?", "SPLIT", "IS-04-001", "EVD-GDL-2025-p014-01"),
            ("AEO 인증 비용은 IT·IS 투자에 포함되나요?", "NOT", "EX-017", "EVD-FAQ-2025-Q076"),
            ("정보보호 교육 비용은 IS 비용으로 인정되나요?", "IS", "IS-07-001", "EVD-FAQ-2025-Q048"),
            ("정보보호 교육 중 제공한 다과비도 IS 비용으로 인정되나요?", "NOT", "EX-004", "EVD-FAQ-2025-Q046"),
        ]
        for question, judgment, criterion, evd in cases:
            with self.subTest(question=question):
                p = self.run_q(question)
                self.assertEqual(p["judgment"], judgment)
                self.assertIn(criterion, [c["criterion_id"] for c in p["trace"]["candidates"]])
                self.assertIn(evd, p["evidence_codes"])
                self.assertTrue(p["answer"])

    def test_cited_codes_are_all_registered(self) -> None:
        from rag_store import get_store

        store = get_store()
        for q in ("CCTV 구매비는 정보보호 투자로 인정되나요?", "보안관제 서비스 이용료와 인터넷 회선료는 각각 어떻게 분류하나요?"):
            for code in self.run_q(q)["evidence_codes"]:
                self.assertIsNotNone(store.get_evidence(code), code)

    def test_unknown_item_is_not_forced(self) -> None:
        p = self.run_q("제빙기 설치비는 IT 투자액에 들어가나요?")
        self.assertIn(p["judgment"], ("GREY", "UNK"))
        self.assertEqual(p["trace"]["candidates"], [])

    def test_v11_terms_fix_wrong_judgments(self) -> None:
        # v1.0에서 '케이블'·'HDD'·'냉방기'로 잘못 잡히던 품목
        for item, judgment in (("광케이블", "NOT"), ("HDD 폐기", "IS"), ("전산실 냉방기", "IT"), ("서버실 에어컨", "IT")):
            with self.subTest(item=item):
                self.assertEqual(self.run_q(item)["judgment"], judgment)

    def test_multi_criterion_term_raises_conflict(self) -> None:
        p = self.run_q("유지보수 비용은 어떻게 분류하나요?")
        self.assertEqual(p["judgment"], "GREY")
        self.assertTrue(p["trace"]["conflicts"])

    def test_system_info_uses_official_only_filter(self) -> None:
        res = self.graph.invoke(new_state("정보보호 공시 제도 의무 대상과 제출 기한은 언제인가요?"))
        self.assertEqual(res["intent"], "system_info")
        self.assertEqual(res["filter_preset"], "official_only")
        self.assertEqual(res["judgment"], "INFO")
        self.assertTrue(res["reranked_documents"])
        for doc in res["reranked_documents"]:
            self.assertNotEqual(doc.get("doc_type"), "judgment_rule")
            self.assertEqual(doc.get("legal_status"), "current")

    def test_guideline_inquiry_is_not_judged(self) -> None:
        # 자료·방법·절차·인력을 묻는 문의는 IT/IS 판정 없이 공식 근거만 검색한다 (화면 기본 프리셋 with_criteria 포함)
        cases = [
            ("기간통신사업자가 투자액을 산정할 때 필요한 자료는 무엇인가요?", "EVD-FAQ-2025-Q003"),
            ("감리법인 사전점검을 꼭 받아야 하나요, 필수인가요?", "EVD-FAQ-2025-Q002"),
            ("외주 인력 인건비 산정 방법을 알려 주세요", "EVD-FAQ-2025-Q080"),
        ]
        for question, evd in cases:
            with self.subTest(question=question):
                res = self.graph.invoke(new_state(question, "with_criteria"))
                self.assertEqual(res["intent"], "system_info")
                self.assertEqual(res["search_strategy"], "basic")
                self.assertEqual(res["filter_preset"], "official_only")
                self.assertEqual(res["judgment"], "INFO")
                self.assertEqual(res["candidates"], [])
                self.assertIn(evd, res["evidence_codes"])

    def test_question_type_follows_wanted_answer(self) -> None:
        cases = [
            ("사전점검은 필수인가요?", "system_info"),
            ("인력투입 공수를 월 단위 소수점 한 자리까지 계산하는 이유는 무엇입니까?", "system_info"),
            ("내부인건비는 손익계산서상 인건비로만 산정해야 하나요?", "system_info"),
            ("총 임직원 수를 산정할 때 일용직 근로자는 포함되나요?", "system_info"),
            ("허위공시 과태료는 얼마인가요?", "system_info"),
            ("기간통신사업자의 경우, 전용회선 구축 관련 자산은 정보기술 부문 투자액에 포함되나요?", "item_classify"),
            ("보안관제 서비스 이용료는 정보보호 투자인가요?", "item_classify"),
            ("IT 직원 주재 수당은 정보기술 인건비로 볼 수 있나요?", "item_classify"),
            ("유지보수 비용은 어떻게 분류하나요?", "item_classify"),
            ("일반 기업이 전용회선을 임차하면 정보기술 투자로 얼마나 인정되나요?", "item_classify"),
            ("방화벽과 백신의 차이는 무엇인가요?", "criteria_info"),
            ("계약 기간 1년인 방화벽 금액 합계는 얼마인가요?", "calc_tool"),
        ]
        for question, intent in cases:
            with self.subTest(question=question):
                self.assertEqual(classify_input_and_intent(question)["intent"], intent)

    def test_tool_calling_calc_runs_deterministically(self) -> None:
        res = self.graph.invoke(new_state("가상 전표 보안 항목 금액 합계 계산해줘"))
        self.assertEqual(res["intent"], "calc_tool")
        self.assertEqual(res["route"], "tool_calc")
        self.assertIn("가상 전표 집계 도구 결과", res["answer"])


if __name__ == "__main__":
    unittest.main()
