"""BuildDB.py 다층 로컬 인덱스 빌더 테스트 (계획서 8-1 완료 기준 대응).

① SHA-256 불일치 Fail-Fast ② 건수 일치 ③ 멱등성 ④ 구버전 기준 GC ⑤ AEO 핵심 질의
⑥ 용어 사전 다중 매칭 ⑦ official_only 필터 격리 ⑧ 그림 HITL 증분 갱신·영속성
"""

from __future__ import annotations

import json
import shutil
import unittest

import advisor_test_env as env  # noqa: F401  (환경 고정이 먼저)
from build_db.BuildDB import build_index, index_is_current, verify_index
from build_db.local_index import LocalIndex
from build_db.pack_loader import PackIntegrityError, load_pack, sha256_file
from build_db.term_matcher import judgment_label, match_terms

QUIET = lambda _msg: None  # noqa: E731


class TestBuildDB(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out = env.temp_dir("build_main")
        cls.summary = build_index(env.PACK_DIR, cls.out, log=QUIET)
        cls.index = LocalIndex(cls.out)

    def test_counts_match_pack_contract(self) -> None:
        pack = load_pack(env.PACK_DIR)
        counts = self.summary["counts"]
        self.assertEqual(counts["criteria"], 74)
        self.assertEqual(counts["terms"], 853)
        self.assertEqual(counts["evidence"], 299)
        self.assertEqual(counts["figure_queue"], 78)
        placeholders = sum(1 for c in pack.rag_chunks if c.get("chunk_kind") == "figure_placeholder")
        self.assertEqual(counts["chunks_total"], 74 + len(pack.rag_chunks) - placeholders)
        self.assertEqual(counts["vectors"], counts["chunks_total"])
        self.assertTrue(index_is_current(self.out, env.PACK_DIR))

    def test_idempotent_rebuild(self) -> None:
        again = build_index(env.PACK_DIR, self.out, log=QUIET)
        self.assertEqual(again["counts"]["chunks_total"], self.summary["counts"]["chunks_total"])
        self.assertEqual(again["counts"]["vectors"], self.summary["counts"]["vectors"])

    def test_hash_mismatch_fails_fast(self) -> None:
        bad_pack = env.temp_dir("bad_pack") / "KISA_2025.2"
        shutil.copytree(env.PACK_DIR, bad_pack, dirs_exist_ok=True)
        terms = bad_pack / "criteria" / f"criteria_terms_{env.CRITERIA_VERSION}.jsonl"
        terms.write_text(terms.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaises(PackIntegrityError):
            load_pack(bad_pack)

    def test_old_criteria_version_is_garbage_collected(self) -> None:
        out = env.temp_dir("build_gc")
        build_index(env.PACK_DIR, out, log=QUIET)

        pack_next = env.temp_dir("pack_next") / "KISA_2025.2"
        shutil.copytree(env.PACK_DIR, pack_next, dirs_exist_ok=True)
        current = env.CRITERIA_VERSION
        chunks_now = pack_next / "criteria" / f"criteria_chunks_{current}.jsonl"
        rows = [json.loads(line) for line in chunks_now.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["version"] = "v9.9"
            row["chunk_id"] = row["chunk_id"].replace(f"-{current}-", "-v9.9-")
        chunks_next = pack_next / "criteria" / "criteria_chunks_v9.9.jsonl"
        chunks_next.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        manifest = json.loads((pack_next / "manifest.json").read_text(encoding="utf-8"))
        rel = dict(next(r for r in manifest["criteria"]["releases"] if r["version"] == current))
        rel.update({"version": "v9.9", "chunks": "criteria/criteria_chunks_v9.9.jsonl", "chunks_sha256": sha256_file(chunks_next)})
        manifest["criteria"]["releases"].append(rel)
        manifest["criteria"]["current_version"] = "v9.9"
        (pack_next / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        build_index(pack_next, out, log=QUIET)
        index = LocalIndex(out)
        self.assertEqual(index.vectors.stale_criteria_count("v9.9"), 0)
        ids = index.vectors.all_ids()
        self.assertFalse([i for i in ids if f"-{current}-" in i])
        self.assertEqual(len([i for i in ids if "-v9.9-" in i]), 74)

    def test_aeo_query_returns_ex017_and_faq_q76(self) -> None:
        hits = self.index.search(["AEO 비용은 IT·IS 투자에 포함되나요?"], "with_criteria", top_k=3)
        ids = [h["chunk_id"] for h in hits]
        self.assertIn(f"CRIT-KISA_2025.2-{env.CRITERIA_VERSION}-EX-017", ids)
        self.assertIn("EVD-FAQ-2025-Q076", ids)

    def test_term_matching_rules(self) -> None:
        cctv = match_terms(self.index.terms, "CCTV")
        self.assertEqual({t["criterion_id"] for t in cctv}, {"IS-02-007", "EX-009"})
        resolved = self.index.resolve(cctv)
        self.assertEqual([c["criterion_id"] for c in resolved["candidates"]], ["IS-02-007"])
        self.assertEqual(resolved["vetoed"][0]["criterion_id"], "EX-009")
        # 2글자 용어 오탐 방지 · 장소 수식어 제외
        self.assertFalse(match_terms(self.index.terms, "리스크 관리 컨설팅"))
        self.assertFalse([t for t in match_terms(self.index.terms, "서버실 에어컨") if t["term_norm"] == "서버"])
        self.assertEqual(judgment_label("Y", "P"), "GREY")
        self.assertEqual(judgment_label("Y", "Y"), "IS")

    def test_official_only_isolation(self) -> None:
        for q in ("CCTV 정보보호 투자 인정", "회계 정합성 시산표", "AEO 인증 비용"):
            for hit in self.index.search([q], "official_only", top_k=10):
                self.assertNotEqual(hit["doc_type"], "judgment_rule")
                self.assertEqual(hit["legal_status"], "current")

    def test_verify_cli_checks_all_pass(self) -> None:
        results = verify_index(self.out, env.PACK_DIR, log=QUIET)
        self.assertEqual(len(results), 8)
        self.assertTrue(all(r["ok"] for r in results), [r for r in results if not r["ok"]])

    def test_figure_hitl_is_incremental_and_persistent(self) -> None:
        out = env.temp_dir("build_fig")
        build_index(env.PACK_DIR, out, log=QUIET)
        index = LocalIndex(out)
        code = "EVD-GDL-2025-p059-F01"
        self.assertFalse(any(h["chunk_id"] == code for h in index.search(["분류예시표검증어"], "with_criteria")))

        result = index.upsert_figure(code, "정보기술부문 분류예시표검증어 표", "열: 구분 | 예시", ["분류예시표검증어"], "admin", "approved")
        self.assertEqual(result["bundle_version"], f"{env.CRITERIA_VERSION}-h1")
        self.assertTrue(result["vector_indexed"])

        reopened = LocalIndex(out)  # 재시작 가정
        self.assertEqual(reopened.bundle_version, f"{env.CRITERIA_VERSION}-h1")
        self.assertEqual(reopened.figures[code]["hitl_status"], "approved")
        self.assertTrue(any(h["chunk_id"] == code for h in reopened.search(["분류예시표검증어"], "with_criteria")))

        build_index(env.PACK_DIR, out, log=QUIET)  # 팩 재빌드 후에도 사람 검토 결과 유지
        rebuilt = LocalIndex(out)
        self.assertEqual(rebuilt.figures[code]["hitl_status"], "approved")
        self.assertIn(code, rebuilt.chunks)


if __name__ == "__main__":
    unittest.main()
