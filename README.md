# This ISIT Advisor (`apps/advisor`)

**정보보호 공시 판별·근거 검증 로컬 LLM RAG Agent** — AI Shift Track 2기 캡스톤 제출 본체입니다.

기업 회계전표·자산대장 항목이 정보보호 공시의 **IT 투자액 / IS 투자액**에 해당하는지 KISA 가이드라인·고시·판단 기준 문서를 근거코드(`EVD-`, `COM-`, `CMP-`, `CASE-`)로 인용해 판별하고, 확정 불가 항목은 `GREY` / `UNK`로 분리해 사람 검토(HITL)로 안내합니다.

---

## 핵심 설계 원칙

1. **로컬 LLM 전용 (외부 API 금지)**: 모든 추론·임베딩·Vector DB는 로컬 환경에서 동작하며, 기업 데이터를 외부 API로 전송하지 않습니다.
2. **가상 데이터 + 공개 문서 전용**: 본 저장소와 발표용 서버에는 **가상 전표(`data/synthetic/`)와 공개 문서(KISA 가이드라인·고시·자체 기준)**만 사용합니다. 실제 기업 원장과 저신뢰 외부 채팅 기록은 절대 포함하지 않습니다.
3. **결정 과정 추적성 & 근거 사전화**: Q1~Q5 결정 경로, 근거코드, 원문 페이지·그림 썸네일, 탈락한 대안, 신뢰도를 함께 제시하며 **코드 없는 근거는 인용하지 않습니다**.
4. **차별화 HITL 2종 (각 1회전 시연)**:
   - **PDF 그림 이해 + HITL**: 표·도식 그림 추출 → OCR/VLM 캡션·구조화 → 검토 큐 수정·승인 → 재임베딩 → 채팅 인용
   - **단건 RAGAS + 질문 개선 HITL**: 핵심 3지표(Faithfulness, Answer Relevancy, Context Precision) 산출 → 기준선 대비 상대 진단 → 개선 선택지 재실행 및 전/후 비교

---

## 디렉터리 구조

```text
apps/advisor/
├── README.md
├── AGENTS.md
├── .gitignore
├── build_db/            # BuildDB.py 선행 빌드 (텍스트·표·그림 청킹, 임베딩, Chroma/FAISS, manifest.json)
├── backend/             # FastAPI (REST + SSE /chat/stream, /classify, /evidence/{code}, /hitl/figures, /eval/ragas, /stats/questions, /auth/login) + LangGraph 조건부 Edge
├── frontend/            # Streamlit 멀티페이지 UI (S-01~S-09, 일반 사용자 모바일 퍼스트 + 관리자/LLMOps 4화면)
├── eval/                # RAGAS 정답셋(5개+ 확장) 평가 스크립트 및 ragas_results.csv
├── data/
│   └── synthetic/       # 가상 전표 샘플 (실제 기업 데이터 아님)
└── tests/               # 단위·스모크 테스트 (CI 연동)
```

---

## 캡스톤 일정

- **2026-12-26**: 주제 확정 및 OT (로컬 모델·GPU·RAGAS 채점 모델·서버 시연 조건 확인)
- **2026-12-28**: 기획서 제출 마감
- **2027-01-09**: 최종 발표 및 동작 시연
