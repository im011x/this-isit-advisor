# AGENTS.md — `apps/advisor` 개발 헌법 (캡스톤 Public 제출 경계)

본 저장소(`apps/advisor`)는 **솔데스크 AI Shift Track 2기 캡스톤 제출용(Public GitHub 가능)** 독립 레포입니다. 모든 에이전트와 개발자는 아래 경계와 기술 규칙을 최우선으로 준수합니다.

---

## 1. 절대 경계 규칙 (캡스톤 Public 레포 보호)

1. **Agent + 선행 `BuildDB.py` 범위 고정**:
   - 본 레포에는 RAG Agent(`backend/`, `frontend/`, `eval/`)와 선행 빌드(`build_db/BuildDB.py`)만 작성합니다.
   - 사내 No Internet 제품(`../bolt/`, `../foundry/`의 기업 용어수집기), `../../business/` 사업 구상, `../../soldesk/` 개인 필기를 본 레포에 혼입하거나 언급하지 않습니다.
2. **가상 데이터·공개 문서만 허용**:
   - 실제 기업 원장(`../../shared/sample_ledgers/`), 카카오톡 저신뢰 채팅(`../../inbox/kakaotalk-low-trust/`), 고객사 프로필은 절대 본 레포로 복사하거나 커밋하지 않습니다.
   - 테스트·시연·CI에는 반드시 `data/synthetic/` 가상 데이터와 공개 가이드라인·자체 판단 기준만 사용합니다.
3. **로컬 LLM 원칙 (외부 API 금지)**:
   - OpenAI/Anthropic/Gemini 등 상용 외부 LLM API로 기업 맥락이나 질의를 전송하는 코드를 기본 경로에 두지 않습니다.
   - 인터넷 검색 기능(S-08)은 반드시 사용자 승인 게이트를 거치며, 기업 내부 맥락을 검색어에 포함하지 않습니다.

---

## 2. 핵심 아키텍처 요구사항 (필수 요건 대응)

- **LangGraph 2단계 조건부 Edge**:
  1. 입력 유형 판별(문장·질문 / 복합명사 / 단일 단어 / 모호·불명) → 의도 분류(제도 질문 / 기준 질문 / 항목 판별 Q1~Q5 / 금액 계산 Tool Calling)
  2. 근거 검증 및 충돌 탐지 → 근거 부족·충돌 시 `GREY`/`UNK` 및 되묻기 HITL 분기
- **Advanced RAG 4종 필수**: Metadata Filter(`doc_type`, `legal_status`, `guideline_year`, `hitl_status`), Multi-Query, Reranking, Query Routing (+ 선택 HyDE).
- **근거코드 의무화**: `EVD-`, `COM-`, `CMP-`, `CASE-` 코드 없는 근거는 인용 금지. `GET /evidence/{code}`로 조회·역추적 가능해야 합니다.
- **차별점 시연 2종 (MVP 1회전 집중)**:
  - PDF 그림 이해 + HITL(`POST /hitl/figures` → 재임베딩 → `manifest.json` 버전 갱신 → 채팅 인용)
  - 단건 RAGAS(핵심 3지표) + 질문 개선 선택지 → 재실행 전/후 비교
- **로컬 로그인·통계·모바일 퍼스트 UI**: SQLite + bcrypt/JWT 로컬 인증(`admin`/`user`), 질문 통계(`question_logs`), Streamlit 일반 사용자 화면 모바일 퍼스트(세로 1열·`st.expander`).
- **Docker & GitHub Actions**: Backend/Frontend `Dockerfile` + `docker-compose.yml`, 모델·Vector DB·SQLite 볼륨 분리. CI는 lint·단위 테스트·Docker 빌드·가상 데이터 스모크 테스트만 수행.
