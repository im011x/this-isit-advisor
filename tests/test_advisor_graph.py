"""LangGraph 2단계 조건부 Edge 및 입력 유형/의도 분기 단위 테스트."""

from __future__ import annotations

import os
import sys
import unittest

os.environ["USE_LOCAL_LLM"] = "false"

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from advisor_common import final_payload  # noqa: E402
from graph_rag import build_graph, new_state  # noqa: E402


class TestAdvisorGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = build_graph()

    def test_single_word_cctv_returns_grey_table_not_forced_single(self) -> None:
        res = self.graph.invoke(new_state("CCTV"))
        self.assertEqual(res["input_type"], "single_word")
        self.assertEqual(res["judgment"], "GREY")
        self.assertIn("EVD-GDL-2025-p060-01", res["evidence_codes"])
        self.assertIn("IS-02-007", res["answer"])

    def test_ambiguous_question_routes_to_clarify_hitl(self) -> None:
        res = self.graph.invoke(new_state("에어컨 비용은요?"))
        self.assertEqual(res["input_type"], "ambiguous")
        self.assertEqual(res["route"], "clarify")
        self.assertEqual(res["judgment"], "GREY")
        self.assertGreaterEqual(len(res["clarify_options"]), 2)

    def test_five_core_capstone_questions(self) -> None:
        cases = [
            ("서버실 에어컨 설치비는 IT 투자액에 들어가나요?", "IT", "EVD-GDL-2025-p059-01"),
            ("CCTV 구매비는 정보보호 투자로 인정되나요?", "GREY", "EVD-GDL-2025-p060-01"),
            ("보안관제 전용회선 이용료와 일반 인터넷회선비는 어떻게 다르게 분류하나요?", "IS", "EVD-FAQ-2025-Q042"),
            ("스마트냉장고를 구내식당에 설치했는데 IT 자산으로 잡아야 하나요?", "NOT", "EVD-GDL-2025-p059-01"),
            ("정보보호 교육훈련비는 IS 비용으로 인정되나요? 일반 직무교육과 차이는요?", "IS", "EVD-FAQ-2025-Q068"),
        ]
        for question, expected_judgment, expected_evd in cases:
            with self.subTest(question=question):
                res = self.graph.invoke(new_state(question))
                payload = final_payload(res, 0.1)
                self.assertEqual(payload["judgment"], expected_judgment)
                self.assertIn(expected_evd, payload["evidence_codes"])
                self.assertTrue(payload["answer"])

    def test_aeo_question_cites_ex017_and_faq_q76(self) -> None:
        res = self.graph.invoke(new_state("AEO 인증 비용은 IT·IS 투자에 포함되나요?"))
        self.assertEqual(res["judgment"], "NOT")
        self.assertIn("EVD-FAQ-2025-Q076", res["evidence_codes"])

    def test_system_info_uses_official_only_filter(self) -> None:
        res = self.graph.invoke(new_state("정보보호 공시 제도 의무 대상과 제출 기한은 언제인가요?"))
        self.assertEqual(res["intent"], "system_info")
        self.assertEqual(res["filter_preset"], "official_only")
        for doc in res.get("reranked_documents") or []:
            self.assertNotEqual(doc.get("doc_type"), "judgment_rule")
            self.assertEqual(doc.get("legal_status"), "current")

    def test_tool_calling_calc_runs_deterministically(self) -> None:
        res = self.graph.invoke(new_state("가상 전표 보안 항목 금액 합계 계산해줘"))
        self.assertEqual(res["intent"], "calc_tool")
        self.assertEqual(res["route"], "tool_calc")
        self.assertIn("가상 전표 집계 도구 결과", res["answer"])


if __name__ == "__main__":
    unittest.main()
