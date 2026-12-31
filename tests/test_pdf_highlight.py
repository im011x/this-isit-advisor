"""인용 근거 PDF 페이지 박스·핵심어 강조(방법 A) 단위 테스트."""

from __future__ import annotations

import unittest
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

import advisor_test_env  # noqa: F401
import main
from advisor_common import DATA_DIR
from pdf_highlight import find_faq_box
from rag_store import get_store


class TestPdfHighlight(unittest.TestCase):
    def test_all_120_faq_boxes_detected(self) -> None:
        store = get_store()
        doc = next(d for d in store.manifest["documents"] if d["doc_id"] == "faq-2025")
        pdf_path = Path(DATA_DIR) / "raw" / doc["file_name"]
        faq_chunks = [c for c in store.index.chunks.values() if c.get("doc_type") == "faq"]
        self.assertEqual(len(faq_chunks), 120)

        with pymupdf.open(pdf_path) as pdf:
            for c in faq_chunks:
                code = c["evd_code"]
                page = pdf[c["page"] - 1]
                box = find_faq_box(page, code, chunk_text=c.get("text", ""))
                with self.subTest(code=code, page=c["page"]):
                    self.assertIsNotNone(box)
                    assert box is not None
                    self.assertGreater(box.width, 20)
                    self.assertGreater(box.height, 20)
                    self.assertLess(box.height, 0.9 * page.rect.height)

    def test_evidence_page_endpoint_faq_and_guideline(self) -> None:
        with TestClient(main.api) as client:
            faq_raw = client.get("/evidence/EVD-FAQ-2025-Q028/page", params={"highlight": "false"})
            self.assertEqual(faq_raw.status_code, 200)
            self.assertEqual(faq_raw.headers.get("X-Highlight-Mode"), "none")
            self.assertEqual(faq_raw.headers.get("X-Highlight-Boxes"), "0")

            faq_hl = client.get(
                "/evidence/EVD-FAQ-2025-Q028/page",
                params={"q": "휴대용 무전기를 정보기술 자산으로 볼 수 있나요?", "terms": "무전기"},
            )
            self.assertEqual(faq_hl.status_code, 200)
            self.assertEqual(faq_hl.headers.get("content-type"), "image/png")
            self.assertEqual(faq_hl.headers.get("X-Highlight-Mode"), "faq")
            self.assertEqual(faq_hl.headers.get("X-Highlight-Boxes"), "1")
            self.assertGreaterEqual(int(faq_hl.headers.get("X-Highlight-Keywords", "0")), 1)
            self.assertNotEqual(faq_hl.content, faq_raw.content)

            gdl_raw = client.get("/evidence/EVD-GDL-2025-p060-01/page", params={"highlight": "false"})
            gdl_hl = client.get(
                "/evidence/EVD-GDL-2025-p060-01/page",
                params={"q": "CCTV 구매비는 정보보호 투자로 인정되나요?", "terms": "CCTV"},
            )
            self.assertEqual(gdl_hl.status_code, 200)
            self.assertEqual(gdl_hl.headers.get("X-Highlight-Mode"), "keyword")
            self.assertGreaterEqual(int(gdl_hl.headers.get("X-Highlight-Boxes", "0")), 1)
            self.assertGreaterEqual(int(gdl_hl.headers.get("X-Highlight-Keywords", "0")), 1)
            self.assertNotEqual(gdl_hl.content, gdl_raw.content)

            gdl_90 = client.get(
                "/evidence/EVD-GDL-2025-p090-01/page",
                params={"q": "서버실 항온항습기 구입비는 IT 투자액에 들어가나요?", "terms": "항온항습기"},
            )
            self.assertEqual(gdl_90.status_code, 200)
            self.assertEqual(gdl_90.headers.get("X-Highlight-Mode"), "keyword")
            self.assertGreaterEqual(int(gdl_90.headers.get("X-Highlight-Keywords", "0")), 1)


if __name__ == "__main__":
    unittest.main()
