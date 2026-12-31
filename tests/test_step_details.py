"""처리 단계별 사용 데이터(step_details) 및 출처 쿼리 추적 단위 테스트."""

from __future__ import annotations

import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

import advisor_test_env  # noqa: F401
import main
from advisor_common import final_payload
from auth_stats_db import create_access_token
from graph_rag import build_graph, new_state
from routing_graph import build_router


class TestStepDetails(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = build_graph()

    def test_multi_query_and_hybrid_step_details(self) -> None:
        q = "보안관제 서비스 이용료와 인터넷 회선료는 각각 어떻게 분류하나요?"
        state = self.graph.invoke(new_state(q, "with_criteria"))
        payload = final_payload(state, 0.2)
        details = payload["trace"]["step_details"]

        for key in (
            "analyze_query",
            "retrieval",
            "post_processing",
            "reranking",
            "context_compression",
            "verify_evidence",
            "show_result",
        ):
            self.assertIn(key, details)
            self.assertTrue(details[key].get("summary"))

        self.assertTrue(details["retrieval"]["docs"])
        self.assertIn("matched_queries", details["retrieval"]["docs"][0])
        self.assertTrue(details["post_processing"].get("selected"))
        self.assertIsInstance(details["post_processing"].get("dropped"), list)
        self.assertTrue(details["reranking"].get("selected"))
        self.assertIsInstance(details["reranking"].get("dropped"), list)

        if state.get("search_strategy") in ("multi_query", "hybrid"):
            self.assertIn("multi_query", details)
            self.assertTrue(details["multi_query"]["candidates"])
            self.assertTrue(any("기여" in c for c in details["multi_query"]["candidates"]))

    def test_router_rag_and_tool_view_step_details(self) -> None:
        orig_routing = main.ROUTING
        orig_router = main.router_graph
        main.ROUTING = True
        main.router_graph = build_router(main.rag_graph)
        hdr = {"Authorization": "Bearer " + create_access_token("step_tester", "user")}
        try:
            with TestClient(main.api, headers=hdr) as client:
                sid = client.post("/conversation").json()["conversation_id"]
                rag_res = client.post(
                    "/chat",
                    json={"question": "PC", "request_id": uuid4().hex, "conversation_id": sid},
                ).json()
                rag_view = rag_res["trace"]["diagrams"]["views"][0]
                rag_details = rag_view["step_details"]
                for node in ("intent_router", "plan_actions", "execute_actions", "analyze_query", "term_lookup", "verify_evidence", "generate_answer", "show_result"):
                    self.assertIn(node, rag_details, f"missing {node}")

                tool_res = client.post(
                    "/chat",
                    json={"question": "12 * 3", "request_id": uuid4().hex, "conversation_id": sid},
                ).json()
                tool_view = tool_res["trace"]["diagrams"]["views"][0]
                tool_details = tool_view["step_details"]
                for node in ("intent_router", "plan_actions", "execute_actions", "tool"):
                    self.assertIn(node, tool_details, f"missing {node}")
                client.delete("/conversation/" + sid)
        finally:
            main.ROUTING = orig_routing
            main.router_graph = orig_router


if __name__ == "__main__":
    unittest.main()
