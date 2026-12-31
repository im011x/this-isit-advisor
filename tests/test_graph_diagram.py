"""판별 과정 Mermaid 그림 테스트."""

from __future__ import annotations

import json
import re
import unittest

import advisor_test_env  # noqa: F401  (환경 고정이 먼저)
import main
from graph_diagram import SHORT_LABELS, execution_diagram, judgment_diagram


def ask(question: str) -> dict:
    events = "".join(main.event_stream(main.ChatRequest(question=question, username="tester")))
    return json.loads(re.search(r"event: done\ndata: (.+)", events)[1])


class TestGraphDiagram(unittest.TestCase):
    def test_execution_path_marks_only_visited_nodes(self) -> None:
        source = ask("회의비")["trace"]["diagrams"]["execution"]
        visited = re.search(r"class (\S+) visited", source)[1].split(",")
        self.assertEqual(visited, ["analyze_query", "term_lookup", "verify_evidence", "generate_answer", "show_result"])
        self.assertIn("retrieval", re.search(r"class (\S+) skipped", source)[1].split(","))
        self.assertIn('analyze_query("질문 분석")', source)
        # 시작 → 분석 → 사전 → 검증 → 답변 → 정리 → 끝 = 연결선 6개
        self.assertEqual(len(re.search(r"linkStyle (\S+) ", source)[1].split(",")), 6)

    def test_every_graph_node_has_korean_label(self) -> None:
        nodes = set(main.rag_graph.get_graph().nodes) - {"__start__", "__end__"}
        self.assertEqual(nodes, set(SHORT_LABELS))

    def test_judgment_diagram_follows_criteria_values(self) -> None:
        source = ask("CCTV 구매비는 정보보호 투자로 인정되나요?")["trace"]["diagrams"]["judgment"]
        self.assertIn("IS-02-007", source)
        self.assertIn("IS 해당: 조건 확인", source)
        self.assertIn("판정: GREY", source)

    def test_no_judgment_diagram_without_candidates(self) -> None:
        diagrams = ask("이거 돼요?")["trace"]["diagrams"]
        self.assertEqual(diagrams["judgment"], "")
        self.assertIn("clarify", diagrams["execution"])

    def test_question_text_cannot_break_diagram(self) -> None:
        payload = {"question": 'PC"] --> X["<script>`;', "judgment": "IT",
                   "trace": {"candidates": [{"criterion_id": "IT-02-002", "terms": ["PC"], "it_judgment": "Y", "is_judgment": "N"}]}}
        first = judgment_diagram(payload).splitlines()[1]
        self.assertEqual(first.count('"'), 2)
        self.assertNotIn("<", first)

    def test_fallback_graph_without_langgraph(self) -> None:
        self.assertEqual(execution_diagram(object(), ["analyze_query"]), "")


if __name__ == "__main__":
    unittest.main()


def test_full_execution_map_matches_registered_edges():
    from path_view import EDGES, POS, SHORT_LABELS
    from xml.etree import ElementTree

    drawable = main.rag_graph.get_graph()
    registered = {(e.source, e.target) for e in drawable.edges if e.source in SHORT_LABELS and e.target in SHORT_LABELS}
    assert registered == {edge for edge in EDGES if set(edge).issubset(SHORT_LABELS)}
    assert set(SHORT_LABELS).issubset(POS)
    view = ask("회의비")["trace"]["diagrams"]["views"][0]
    assert "retrieval" not in view["nodes"]
    assert "근거 검색" in view["execution"]
    assert view["execution"].count('stroke-width="5"') == len(view["nodes"]) - 1
    for key in ("execution", "judgment"):
        ElementTree.fromstring(view[key])
