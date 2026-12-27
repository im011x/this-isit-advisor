"""다층 저장소(Metadata Filter · 근거 사전 · 그림 HITL) · SQLite 인증/통계 · 단건 RAGAS 테스트."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

os.environ["USE_LOCAL_LLM"] = "false"

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from auth_stats_db import LocalAdvisorDB, verify_access_token  # noqa: E402
from rag_store import AdvisorKnowledgeStore  # noqa: E402
from ragas_single import evaluate_single_ragas  # noqa: E402


class TestRagStoreAndAuth(unittest.TestCase):
    def test_official_only_preset_excludes_judgment_rule_and_reference(self) -> None:
        store = AdvisorKnowledgeStore()
        hits = store.search_chunks(["AEO 인증 비용 회계 정합성"], preset="official_only", top_k=10)
        self.assertTrue(len(hits) > 0)
        for h in hits:
            self.assertNotEqual(h["doc_type"], "judgment_rule")
            self.assertEqual(h["legal_status"], "current")

    def test_evidence_lookup_and_figure_hitl_reembed_cycle(self) -> None:
        store = AdvisorKnowledgeStore()
        evd = store.get_evidence("EVD-FAQ-2025-Q076")
        self.assertIsNotNone(evd)
        self.assertEqual(evd["doc_type"], "faq")

        # 그림 HITL 승인 전에는 검색에서 제외됨
        before_hits = store.search_chunks(["특수분류표키워드Z"], preset="with_criteria")
        self.assertEqual(len(before_hits), 0)

        old_ver = store.bundle_version
        store.upsert_figure_hitl(
            evd_code="EVD-GDL-2025-p059-F01",
            caption="p.59 분류표: 특수분류표키워드Z 전산실 전용 설비만 인정",
            structure_summary="행: 전산실 전용(IT) / 일반 사무실(NOT)",
            keywords=["특수분류표키워드Z", "전산실"],
            reviewer="admin",
            action="corrected",
        )
        self.assertNotEqual(store.bundle_version, old_ver)

        # 승인 후 즉시 검색 및 인용 가능
        after_hits = store.search_chunks(["특수분류표키워드Z"], preset="with_criteria")
        self.assertEqual(len(after_hits), 1)
        self.assertEqual(after_hits[0]["evd_code"], "EVD-GDL-2025-p059-F01")

    def test_sqlite_auth_and_question_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = LocalAdvisorDB(db_path=os.path.join(tmp, "test.sqlite3"))
            auth = db.authenticate("admin", os.environ.get("ADVISOR_DEFAULT_ADMIN_PW", "admin1234!"))
            self.assertIsNotNone(auth)
            self.assertEqual(auth["role"], "admin")
            verified = verify_access_token(auth["access_token"])
            self.assertIsNotNone(verified)
            self.assertEqual(verified["sub"], "admin")

            self.assertIsNone(db.authenticate("admin", "wrong-pw"))

            db.log_question("user", "user", "에어컨 비용은요?", "ambiguous", "item_classify", "GREY", 0.2)
            db.log_question("user", "user", "서버실 에어컨 IT?", "sentence", "item_classify", "IT", 0.4, is_retry=True)
            stats = db.get_question_stats()
            self.assertEqual(stats["total_questions"], 2)
            self.assertEqual(stats["by_intent"][0]["intent"], "item_classify")

    def test_single_ragas_low_relevancy_proposes_improvements(self) -> None:
        short_eval = evaluate_single_ragas(
            question="에어컨 비용은요?",
            answer="설치 장소 확인이 필요합니다.",
            contexts=["전산실 항온항습기 기준"],
            evidence_codes=[],
        )
        self.assertFalse(short_eval["passed"])
        self.assertGreaterEqual(len(short_eval["suggestions"]), 2)

        detailed_eval = evaluate_single_ragas(
            question="서버실 에어컨 설치비는 IT 투자액에 들어가나요?",
            answer="서버실 전용 항온항습기 및 에어컨 설치비는 전산장비 가동 유지 목적 증빙 시 IT 투자액으로 검토합니다.",
            contexts=["서버실 전용 항온항습기 및 에어컨 설치비는 IT 투자액으로 검토한다."],
            evidence_codes=["EVD-GDL-2025-p059-01"],
        )
        self.assertGreater(
            detailed_eval["scores"]["answer_relevancy"],
            short_eval["scores"]["answer_relevancy"],
        )


if __name__ == "__main__":
    unittest.main()
