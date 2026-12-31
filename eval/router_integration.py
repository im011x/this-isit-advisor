"""Fresh synthetic workflow checks with real local classification and offline retrieval."""
import json
import os
from functools import partial
from time import perf_counter

import router_smoke  # noqa: F401 (temporary index and offline retrieval)
import main
import routing_graph
from auth_stats_db import create_access_token
from intent_router import ollama_predict, route_question
from fastapi.testclient import TestClient

# Each expectation is defined before execution. No document or real account input.
SCENARIOS = [
    ("정보보호 공시 신청 기한이 언제인가요?", ["S"], ""),
    ("부서의 사내 지출 담당자를 알려 주세요", ["X"], ""),
    ("거래 명세서의 중복을 확인해 주세요", ["V"], ""),
    ("계산해주세요", ["A"], "edit"),
    ("32 / 4", ["C"], ""),
    ("제주시 기온을 확인해 줘", ["W"], "tool"),
    ("GBP 환율은 얼마인가요?", ["F"], "tool"),
    ("가상 전표에서 클라우드 비용 합계 조회", ["L"], "tool"),
    ("정정 절차와 사내 예산 담당자를 알려줘", ["S", "X"], ""),
    ("제출 기한과 원장 중복 여부를 확인해줘", ["S", "V"], ""),
    ("판별만", ["P"], ""),
    ("사무실에서 사용하는 무선 공유기는 IT 투자에 포함되나요?", ["I"], ""),
    ("설치비도요?", ["I"], "context"),
]


def main_check():
    main.ROUTING = True
    main.router_graph = routing_graph.build_router(main.rag_graph)
    routing_graph.route_question = partial(route_question, predict=ollama_predict)
    os.environ["ROUTER_TIMEOUT"] = "30"
    token = create_access_token("demo", "user")
    with TestClient(main.api, headers={"Authorization": "Bearer " + token}) as client:
        for i, (q, expected, kind) in enumerate(SCENARIOS, 1):
            if i != len(SCENARIOS):
                sid = client.post("/conversation").json()["conversation_id"]
            start = perf_counter()
            response = client.post("/chat", json={"question": q, "conversation_id": sid, "request_id": str(i)})
            response.raise_for_status()
            result = response.json()
            trace = result["trace"]["routing"]
            pending = next((p["kind"] for p in result["pending"]), "")
            codes = trace["codes"]
            print(json.dumps(dict(case=i, expected=expected, codes=codes, need=kind, pending=pending,
                                  reason=trace["reason"], model=trace["model"], status=result["status"],
                                  seconds=round(perf_counter() - start, 3))), flush=True)


if __name__ == "__main__":
    main_check()
