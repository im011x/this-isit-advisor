"""Optional local Ollama smoke test. Only the synthetic prompts below leave this process."""
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import advisor_test_env  # noqa: E402,F401
from intent_router import ollama_predict, route_question  # noqa: E402

CASES = [
    ("사무실의 문서 파쇄기 구입비는 정보보호 투자 항목인가요?", "", "I", "independent"),
    ("공시 정정 신청은 어디서 접수하나요?", "비품 구입 문의", "S", "independent"),
    ("외주 보안 인력의 근무 기간을 연평균으로 산정하는 방법은?", "", "M", "independent"),
    ("첨부한 명세서에서 중복된 행을 검사해 줘", "", "V", "independent"),
    ("우리 회사에서 정보보호 예산 담당자를 찾아 줘", "", "X", "independent"),
    ("망분리의 뜻을 설명해 주세요", "", "D", "independent"),
    ("75 * 8", "", "C", "independent"),
    ("가상 장부의 교육 지출은 총 몇 건인가요?", "", "L", "independent"),
    ("내일 대전시 날씨 알려줘", "", "W", "independent"),
    ("오늘 USD 환율을 확인해 줘", "", "F", "independent"),
    ("앞으로 판별만 보여 줘", "", "P", "independent"),
    ("이 채팅 화면에서 검색 범위를 어떻게 바꿔요?", "", "U", "independent"),
    ("안녕하세요!", "", "G", "independent"),
    ("감자전 만드는 법을 알려줘", "", "O", "independent"),
    ("그건요?", "", "A", "missing"),
    ("임차료도요?", "매장 무인 계산기 구입비의 IT 투자 해당 여부", "I", "restore"),
    ("공시 제출 의무를 설명하고 첨부한 문서의 누락 열을 검사해 주세요", "", "SV", "independent"),
    ("정정 신청 절차를 알려주고 사내 담당자도 찾아줘", "", "SX", "independent"),
]


def main():
    for i, (q, ctx, codes, need) in enumerate(CASES, 1):
        start = perf_counter()
        result = route_question(q, ctx, predict=ollama_predict)
        pred = result.selected
        print(json.dumps(dict(case=i, expected=codes, expected_context=need, primary=pred.primary,
                              intents="".join(pred.intents), context=pred.context_need, reason=result.reason,
                              seconds=round(perf_counter() - start, 3))), flush=True)


if __name__ == "__main__":
    main()
