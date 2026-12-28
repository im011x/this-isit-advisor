"""사전 미등록 품목의 유사 용어 판정 테스트 (고정 벡터 사용, 외부 모델 불필요)."""

from __future__ import annotations

import unittest
from unittest import mock

import advisor_test_env  # noqa: F401  (환경 고정이 먼저)
import semantic_match
from advisor_common import final_payload
from graph_rag import build_graph, new_state
from rag_store import get_store
from semantic_match import SemanticTermMatcher, content_text, extract_item


class FakeEmbedder:
    """지정한 용어와의 코사인 유사도를 정확히 재현하는 임베더 (나머지 용어는 유사도 0)."""

    backend = "fake"

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            s = self.scores.get(text)
            if text == "시험품목":
                out.append([1.0, 0.0, 0.0])
            elif s is not None:
                out.append([s, (1 - s * s) ** 0.5, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out


class TestSemanticMatch(unittest.TestCase):
    def setUp(self) -> None:
        self.index = get_store().index

    def match(self, scores: dict[str, float], vetoed: set[str] | None = None):
        with mock.patch.object(self.index, "embedder", FakeEmbedder(scores)):
            return SemanticTermMatcher(self.index).match("시험품목", vetoed)

    def test_agreeing_neighbors_give_judgment(self) -> None:
        hit = self.match({"노트북": 0.70, "데스크탑": 0.66, "태블릿": 0.62})
        self.assertEqual((hit["label"], hit["criterion_id"]), ("IT", "IT-02-002"))

    def test_disagreeing_neighbors_are_held(self) -> None:
        self.assertIsNone(self.match({"노트북": 0.70, "의자": 0.68, "태블릿": 0.66}))

    def test_low_similarity_is_held(self) -> None:
        self.assertIsNone(self.match({"노트북": 0.64, "데스크탑": 0.63, "태블릿": 0.62}))
        self.assertIsNone(self.match({"노트북": 0.71, "데스크탑": 0.55, "태블릿": 0.53}))

    def test_vetoed_criterion_is_never_used(self) -> None:
        self.assertIsNone(self.match({"노트북": 0.70, "데스크탑": 0.66, "태블릿": 0.62}, {"IT-02-002"}))

    def test_extract_item(self) -> None:
        cases = {
            "서버실 에어컨 설치비는 IT 투자액에 들어가나요?": "서버실 에어컨",
            "녹취 장비의 정보기술 해당 여부": "녹취 장비",
            "맥북 구매비는 IT 투자인가요?": "맥북",
            "이거 돼요?": "",
            "그거 비용": "",
            "잡비": "",
            "보안 경비 용역": "",
            "POS와 PDA 일체형": "",
        }
        for question, item in cases.items():
            with self.subTest(question=question):
                self.assertEqual(extract_item(question), item)

    def test_content_text_drops_stopwords_but_keeps_modifiers(self) -> None:
        for text, expected in (("보안관제 서비스", "보안관제"), ("정보보호 관련 교육", "정보보호 교육"), ("서비스", "서비스")):
            with self.subTest(text=text):
                self.assertEqual(content_text(text), expected)

    def test_graph_marks_semantic_judgment_as_estimate(self) -> None:
        scores = {"노트북": 0.70, "데스크탑": 0.66, "태블릿": 0.62}
        with mock.patch.object(self.index, "embedder", FakeEmbedder(scores)), mock.patch.object(semantic_match, "_matcher", None):
            hit = semantic_match.find_semantic_match(get_store(), "시험품목")
        with mock.patch("graph_rag.find_semantic_match", return_value=hit):
            p = final_payload(build_graph().invoke(new_state("시험품목")), 0.1)
        self.assertEqual(p["judgment"], "IT")
        self.assertLessEqual(p["confidence"], 0.6)
        self.assertIn("유사 용어 기반 추정", p["answer"])
        self.assertTrue(p["evidence_codes"])

    def test_mock_embedding_disables_semantic_judgment(self) -> None:
        self.assertIsNone(semantic_match.find_semantic_match(get_store(), "맥북"))


if __name__ == "__main__":
    unittest.main()
