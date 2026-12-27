"""This ISIT Advisor RAGAS 배치 평가 스크립트 (run_ragas_eval.py)

Test4_3.py 패턴을 계승하여 eval_set.csv 5문항을 그래프에 실행하고
핵심 3지표(Faithfulness, Answer Relevancy, Context Precision)를 eval/ragas_results.csv에 저장한다.
로컬 전용 실행 (RAGAS_DO_NOT_TRACK=true, 외부 API 호출 금지).
"""

from __future__ import annotations

import csv
import os
import sys
import time

os.environ["RAGAS_DO_NOT_TRACK"] = "true"

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from advisor_common import final_payload, log_call, log_result, log_title  # noqa: E402
from graph_rag import build_graph, new_state  # noqa: E402
from ragas_single import evaluate_single_ragas  # noqa: E402

EVAL_FILE = os.path.join(os.path.dirname(__file__), "eval_set.csv")
RESULT_CSV = os.path.join(os.path.dirname(__file__), "ragas_results.csv")
# 주의: 현재 3지표는 ragas 라이브러리가 아닌 토큰 겹침 기반 근사치(proxy)다. 실제 RAGAS(로컬 JUDGE_MODEL) 연동 전까지 발표 수치로 쓰지 않는다.
METRIC_MODE = "proxy-token-overlap"


def load_eval_set(path: str = EVAL_FILE) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_batch_eval(output_csv: str = RESULT_CSV) -> list[dict]:
    log_title(
        "Advisor-Eval",
        "정답셋(eval_set.csv) 기반 RAGAS 핵심 3지표 배치 평가",
        "LangGraph 실행 결과를 수집하고 Faithfulness · Answer Relevancy · Context Precision을 CSV로 저장한다",
    )
    rows = load_eval_set()
    graph = build_graph()
    results = []

    for idx, row in enumerate(rows, 1):
        question = row["question"]
        log_call(f"{idx}번 평가", question=question)
        started = time.perf_counter()
        state = graph.invoke(new_state(question))
        elapsed = time.perf_counter() - started
        payload = final_payload(state, elapsed)

        eval_out = evaluate_single_ragas(
            question=question,
            answer=payload["answer"],
            contexts=payload["contexts"],
            evidence_codes=payload["evidence_codes"],
        )
        scores = eval_out["scores"]
        record = {
            "no": idx,
            "question": question,
            "judgment": payload["judgment"],
            "expected_judgment": row.get("expected_judgment", ""),
            "judgment_match": payload["judgment"] == row.get("expected_judgment", payload["judgment"]),
            "evidence_codes": ";".join(payload["evidence_codes"]),
            "reference_source": row.get("reference_source", ""),
            "faithfulness": scores["faithfulness"],
            "answer_relevancy": scores["answer_relevancy"],
            "context_precision": scores["context_precision"],
            "seconds": payload["seconds"],
            "metric_mode": METRIC_MODE,
        }
        results.append(record)
        log_result(
            f"판정={payload['judgment']} · 근거={record['evidence_codes']} "
            f"· F={scores['faithfulness']:.3f}, AR={scores['answer_relevancy']:.3f}, CP={scores['context_precision']:.3f}"
        )

    fieldnames = [
        "no",
        "question",
        "judgment",
        "expected_judgment",
        "judgment_match",
        "evidence_codes",
        "reference_source",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "seconds",
        "metric_mode",
    ]
    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    log_result(f"평가 결과 저장 완료: {output_csv} ({len(results)}문항)")
    return results


if __name__ == "__main__":
    run_batch_eval()
