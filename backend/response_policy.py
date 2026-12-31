"""User preferences and guided responses."""
import re

BRIEF = "판별만"
FULL = "종합 안내"
AUTO = "자동"
MODES = {BRIEF: "brief", FULL: "full", AUTO: "auto"}


def choose_mode(d, q, fresh, choice=None):
    if choice:
        if choice == BRIEF:
            d.brief_votes += 1
        return MODES[choice]
    if fresh:
        d.count += 1
    if re.search("자세히|종합|상세", q):
        return "full"
    if d.mode != "auto":
        return d.mode
    if fresh and d.count >= 3:
        if d.count >= 5 and d.brief_votes >= 2:
            return "brief"
        return "ask"
    return "full"


def guidance(code, q):
    if code == "X":
        return "unavailable", "등록된 담당자 정보가 없습니다. 사내 조직도나 담당 부서의 공식 문의 경로를 확인해 주세요."
    if code == "V":
        text = "파일 검증은 현재 지원하지 않습니다. 검토할 원자료가 필요하며 검사는 수행되지 않았습니다."
        if "음수" in q:
            text = "먼저 부호 규칙과 취소·정정 전표를 대조해 주세요. 원인은 원본 확인 전까지 단정할 수 없습니다. " + text
        return "needs_file", text
    if code == "G":
        return "done", "안녕하세요. 정보보호 공시 관련 질문을 입력해 주세요."
    if code == "U":
        return "done", "대표 질문을 고르거나 직접 입력하세요. 검색 범위와 응답 방식을 별도로 선택할 수 있습니다."
    if code == "O":
        return "unsupported", "정보보호 공시 상담 범위를 벗어난 질문입니다."
    return "needs_input", "판단할 대상과 질문을 조금 더 구체적으로 알려 주세요."


def clarification_choices(q, codes):
    """Map a displayed choice to a server-owned intent and a concrete question."""
    if "C" in codes or re.search(r"계산|연산", q):
        return {
            "투자액 산정 기준": ("M", f"{q} / 투자액 산정 기준을 알려 주세요."),
            "정보보호 투자 비율 계산 방법": ("M", f"{q} / 정보보호 투자 비율을 구하는 방법을 설명해 주세요."),
            "직접 계산할 수식 입력": ("C", q),
        }
    if re.search(r"회선|통신망|통신사|네트워크", q):
        return {
            "회선 구축 자산의 IT 투자 포함 여부": ("I", f"{q} / 회선 구축 자산의 IT 투자 포함 여부를 알려 주세요."),
            "회선 임차료의 IT 투자 포함 여부": ("I", f"{q} / 회선 임차료의 IT 투자 포함 여부를 알려 주세요."),
            "구축비와 임차료의 산정 기준 비교": ("M", f"{q} / 회선 구축비와 임차료의 산정 기준을 비교해 주세요."),
        }
    if re.search(r"임차|유지보수|구입비|구매비|설치비|수수료|사용료", q):
        return {
            f"{target} 관련 비용": ("I", f"{target} 관련 비용의 정보기술·정보보호 투자 해당 여부를 알려 주세요. 원래 질문은 ‘{q}’입니다.")
            for target in ("서버·전산 장비", "보안 장비", "소프트웨어", "통신 회선")
        }
    if re.search(r"외주|인력|인건비|공수", q):
        return {
            "인력 산정 대상": ("M", f"{q} / 인력 산정 대상과 제외 기준은 무엇인가요?"),
            "투입 공수 산정 방법": ("M", f"{q} / 투입 공수는 어떻게 산정하나요?"),
            "인건비 증빙 자료": ("S", f"{q} / 인건비 산정에 필요한 증빙 자료는 무엇인가요?"),
        }
    if re.search(r"공시|제출|신고|정정|신청", q):
        return {
            "공시 대상과 의무": ("S", f"{q} / 공시 대상과 의무를 알려 주세요."),
            "제출 절차와 기한": ("S", f"{q} / 제출 절차와 기한을 알려 주세요."),
            "제출 서류와 증빙": ("S", f"{q} / 필요한 제출 서류와 증빙을 알려 주세요."),
            "정정 신청 방법": ("S", f"{q} / 정정 신청 방법을 알려 주세요."),
        }
    options = {
        "I": ("IT·정보보호 투자 해당 여부", "어떤 항목이 정보기술·정보보호 투자에 해당하나요?"),
        "M": ("투자액 산정 방법", "정보보호 투자액 산정 방법을 알려 주세요."),
        "S": ("공시 대상과 제출 절차", "공시 대상과 제출 절차를 알려 주세요."),
        "D": ("용어와 판정 기준", "정보기술과 정보보호의 개념과 판정 기준을 설명해 주세요."),
    }
    choices = {}
    for code in dict.fromkeys([*codes, *options]):
        if code in options:
            label, detail = options[code]
            choices[label] = (code, f"{q} / {detail}")
    return choices
