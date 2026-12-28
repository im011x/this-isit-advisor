"""다층 저장소(Metadata Filter · 근거 사전 · 그림 HITL) · SQLite 인증/통계 · 단건 RAGAS 테스트."""

from __future__ import annotations

import os
import tempfile
import unittest

import advisor_test_env as env  # noqa: F401  (환경 고정이 먼저)
from auth_stats_db import LocalAdvisorDB, verify_access_token
from rag_store import AdvisorKnowledgeStore
from ragas_single import evaluate_single_ragas


class TestRagStoreAndAuth(unittest.TestCase):
    def test_official_only_preset_excludes_judgment_rule_and_reference(self) -> None:
        store = AdvisorKnowledgeStore()
        hits = store.search_chunks(["AEO 인증 비용 회계 정합성"], preset="official_only", top_k=10)
        self.assertTrue(len(hits) > 0)
        for h in hits:
            self.assertNotEqual(h["doc_type"], "judgment_rule")
            self.assertEqual(h["legal_status"], "current")

    def test_evidence_lookup_uses_real_pack_catalog(self) -> None:
        store = AdvisorKnowledgeStore()
        evd = store.get_evidence("EVD-FAQ-2025-Q076")
        self.assertIsNotNone(evd)
        self.assertEqual(evd["doc_type"], "faq")
        self.assertIn("AEO", evd["title"])
        self.assertIn("EX-017", evd["linked_criteria"])
        self.assertEqual(len(store.list_evidences()), 299)
        crit = store.get_evidence(f"CRIT-KISA_2025.2-{env.CRITERIA_VERSION}-IS-02-007")
        self.assertEqual(crit["trust_level"], "self_criteria")
        self.assertIsNone(store.get_evidence("COM-00041"))  # 팩에 없는 코드는 조회되지 않음

    def test_figure_hitl_reembed_cycle_persists(self) -> None:
        index_dir = str(env.temp_dir("store_fig"))
        store = AdvisorKnowledgeStore(index_dir=index_dir)
        before = store.search_chunks(["특수분류표키워드Z"], preset="with_criteria")
        self.assertNotIn("EVD-GDL-2025-p059-F01", [h["chunk_id"] for h in before])  # 승인 전 그림은 색인 제외

        old_ver = store.bundle_version
        store.upsert_figure_hitl(
            evd_code="EVD-GDL-2025-p059-F01",
            caption="p.59 분류표: 특수분류표키워드Z 정보기술부문 자산 및 서비스 분류 예시",
            structure_summary="열: 구분 | 인정 예시 | 불인정 예시",
            keywords=["특수분류표키워드Z", "분류표"],
            reviewer="admin",
            action="corrected",
        )
        self.assertNotEqual(store.bundle_version, old_ver)
        hits = store.search_chunks(["특수분류표키워드Z"], preset="with_criteria")
        self.assertEqual(hits[0]["evd_code"], "EVD-GDL-2025-p059-F01")
        self.assertEqual(store.get_evidence("EVD-GDL-2025-p059-F01")["trust_level"], "human_verified")

        restarted = AdvisorKnowledgeStore(index_dir=index_dir)  # 서버 재시작 가정
        self.assertEqual(restarted.bundle_version, store.bundle_version)
        self.assertEqual(restarted.get_figure("EVD-GDL-2025-p059-F01")["hitl_status"], "corrected")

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
