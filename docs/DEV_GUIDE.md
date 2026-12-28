# 개발 가이드 — GPU 개발 서버 + VS Code Remote-SSH

이 문서는 개발 서버에서 `git clone` 후 VS Code로 작업을 이어 가기 위한 준비 절차와, 현재 상태·남은 작업 목록입니다.

---

## 1. 최초 준비 (서버에서 1회)

```bash
git clone https://github.com/im011x/this-isit-advisor.git
cd this-isit-advisor

python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
```

`.env`에서 확인할 값:

| 키 | 호스트에서 직접 실행(VS Code) | Docker Compose 실행 |
|---|---|---|
| `OLLAMA_URL` | 서버의 Ollama 주소 (예: `http://127.0.0.1:11434`) | `http://sdt-ollama-class:11434` (공용 네트워크) |
| `ADVISOR_EMBED_BACKEND` | `ollama` 권장 (`auto`는 연결 실패 시 mock으로 조용히 대체) | 동일 |
| `ADVISOR_AUTH_SECRET`, `ADVISOR_DEFAULT_*_PW` | 개발용 값이라도 기본값에서 바꾸기 | 동일 |

Ollama에 모델이 있는지 확인: `ollama list` → `bge-m3`, `qwen3.5:4b`, `qwen3.5:9b`(채점용).

## 2. 인덱스 빌드 (bge-m3)

```bash
python build_db/BuildDB.py --pack-dir data/pack/KISA_2025.2 --out-dir vectorstore \
    --embed-backend ollama --embed-model bge-m3 --verify
```

- 기대 결과: `검증 결과: 8/8 통과`, 로그에 `Layer 2 벡터(chroma, ollama/bge-m3, dim=1024)`.
- `truncate=False`로 호출하므로 8K를 넘는 청크가 있으면 오류로 바로 드러납니다(조용히 잘리지 않음).
- 모델을 바꾸면 `--rebuild`가 필요합니다. 그림 HITL 승인 이력은 재빌드해도 보존됩니다.
- 이전에 mock으로 자동 빌드된 `vectorstore/`가 있으면 `--rebuild`로 다시 만드세요.

VS Code: `Ctrl+Shift+P` → **Tasks: Run Task** → `BuildDB: Ollama bge-m3 빌드 + 검증`.

## 3. 실행 · 테스트 (VS Code)

| 목적 | VS Code | 명령 |
|---|---|---|
| 백엔드 + 프론트 | Run and Debug → **Backend + Frontend** | `:8017` (Swagger `/docs`), `:8517` |
| 전체 테스트 | Tasks → `Tests: 전체` 또는 Testing 탭 | `python -m unittest discover -s tests` |
| 린트 | Tasks → `Lint: flake8` | `python -m flake8 build_db backend frontend eval tests` |
| 정답셋 평가 | Run and Debug → **Eval** | `python eval/run_ragas_eval.py` |

- 테스트는 [tests/advisor_test_env.py](../tests/advisor_test_env.py)가 mock 임베더·numpy·regex 토크나이저·임시 인덱스로 고정하므로 Ollama 없이 결정론적으로 돕니다. 실제 bge-m3 품질은 2절 빌드 + 평가로 확인합니다.
- 원격 포트 접근은 VS Code **Ports** 탭에서 8017/8517 포워딩.

---

## 4. 현재 구조 요약

```mermaid
flowchart LR
    P["data/pack/KISA_2025.2<br/>manifest·기준74·용어853·원문304·근거299·그림78"] --> B["build_db/BuildDB.py<br/>해시검증 · 멱등 upsert · GC"]
    B --> L1["Layer1 SQLite<br/>advisor_index.sqlite"]
    B --> L2["Layer2 Chroma(없으면 numpy)"]
    B --> L3["Layer3 BM25(kiwi/regex)"]
    L1 & L2 & L3 --> X["build_db/local_index.py<br/>용어사전→BM25+Dense→EVD조인→RRF"]
    X --> R["backend/rag_store.py"] --> G["backend/graph_rag.py<br/>기준표 기반 판정"]
```

- **판정은 LLM이 아니라 기준표에서 계산**합니다([build_db/term_matcher.py](../build_db/term_matcher.py)): `it_judgment`/`is_judgment` → `IT · IS · NOT · GREY`, 항목별로 다르면 `SPLIT`, `exclude` 용어는 해당 기준을 탈락시킵니다. LLM(`USE_LOCAL_LLM=true`)은 설명문만 씁니다.
- 인용 근거코드는 근거 원장에 등록된 것만 통과합니다(`EVD-*`, 승인된 그림, `CRIT-*`). `COM-`/`CASE-` 원장은 아직 없습니다.
- 백엔드는 인덱스가 없거나 팩 해시가 다르면 기동 시 자동 빌드합니다.
- 그림 검토 큐에서 근거를 선택하면 백엔드가 `data/raw/`의 공개 PDF에서 해당 페이지를 PNG로 렌더링합니다. 로컬 실행 환경은 `pip install -r requirements-dev.txt`로 PyMuPDF를 설치하고, Docker 실행 환경은 백엔드 이미지를 다시 빌드합니다.

## 5. 남은 작업 (우선순위)

| # | 작업 | 위치 | 완료 기준 |
|---|---|---|---|
| B-1 | **bge-m3 실빌드 검증** | 2절 | `--verify` 8/8, 정답셋 6문항 `judgment_match=True` |
| B-2 | **API 권한 적용** | [backend/main.py](../backend/main.py), [frontend/app.py](../frontend/app.py) | `/hitl/figures`(POST)·`/stats`·`/admin/*`는 admin 토큰 필수, `username/role`은 요청 본문이 아니라 토큰에서 추출, 프론트는 `Authorization: Bearer` 전송 |
| B-3 | **실제 RAGAS 연동** | [backend/ragas_single.py](../backend/ragas_single.py), [eval/run_ragas_eval.py](../eval/run_ragas_eval.py) | 실행 경로는 `ragas` + 로컬 `JUDGE_MODEL`(Ollama), CI는 현행 근사치 유지. 결과 CSV `metric_mode`로 구분 |
| B-5 | Public 레포 정리 | [ci/deploy.yml](../ci/deploy.yml) | CD 단계의 사내 배포 정보(SSH 호스트·runner 라벨·서버 경로) 제거 또는 일반화 |
| B-6 | compose 분리 | [docker-compose.yml](../docker-compose.yml) | 개발(`--reload`·바인드 마운트)과 시연용 분리, 외부 네트워크 선택화 |
| B-7 | 기본 비밀번호·시크릿 경고 | [backend/auth_stats_db.py](../backend/auth_stats_db.py) | 기본값이면 기동 시 경고(시연 모드 외 실패) |
| B-8 | Reranker 측정 | `USE_RERANKER=true` + `sentence-transformers` | 지연 시간 측정 후 on/off 결정 |
| B-9 | 문서 정합 | `AGENTS.md`(가상 데이터 문구), 설계서·테스트 가이드 v1.1 | `data/synthetic/` 삭제 결정 반영, `SPLIT` 라벨·BuildDB 구조 반영 |

## 6. 알려진 한계

- 용어 매칭: 3글자 이상 한글 용어는 형태소 분석(kiwipiepy) 경계와 앞뒤가 맞을 때만 맞춥니다(`마이크로소프트`≠`마이크`). 2글자 한글 용어는 어절 시작 + 허용 접미(비·료·대 등) 규칙을 쓰고, `~실`·`~룸`(서버실 등)은 장소 수식어로 보고 제외합니다.
- 단일 단어 입력은 기준이 하나로 특정되면 그 기준의 판정을 일반적인 용도 전제로 안내하고, 여러 기준에 걸리면 `GREY`(기준별 조건표)로 답합니다.
- 같은 `term_norm`이 여러 기준에 걸리는 용어는 39건입니다(기준표 v1.1)(include/exclude 합산, 가이드 문서의 "14건"과 집계 기준이 다름).
- [build_db/term_matcher.py](../build_db/term_matcher.py)의 `DIFFERENT_WORDS` 예외 목록은 kiwipiepy가 없을 때만 씁니다.
- 질문이 기준표의 제외(EX) 계정과목명과 정확히 같으면(회의비·급여 등) 계정 기준으로 `NOT`을 냅니다([backend/account_match.py](../backend/account_match.py)). 지급수수료처럼 IT 기준에 걸린 계정은 계정만으로 판정하지 않습니다.
- 사전에 없는 품목은 가장 비슷한 사전 용어 3개의 판정이 모두 같고 유사도가 1위 0.65·3위 0.60 이상일 때만 **유사 용어 기반 추정**(신뢰도 상한 60%)으로 판정합니다([backend/semantic_match.py](../backend/semantic_match.py)). 그 외에는 GREY/UNK입니다. `ADVISOR_SEMANTIC_JUDGE=false`로 끌 수 있고, mock 임베딩에서는 자동으로 꺼집니다. 임베딩 전에 `서비스`·`장비`·`구입` 같은 불용어를 뺍니다. 수식어(보안·전산 등)의 비중을 낮추면 사전 용어 검증 정확도가 95%→87%로 떨어져 적용하지 않았습니다.
- FAQ 사례집과 같은 질문은 FAQ 원문으로 답합니다([backend/faq_match.py](../backend/faq_match.py)). 기간통신사업자용 FAQ(Q3·Q5)를 다른 주체가 물으면 공식 근거로 **로컬 LLM이 추정**(신뢰도 50%, 사람 확인 필요)하고 S-08 외부 검색 승인 게이트를 띄우며, 주체가 없으면 되묻습니다. 표현이 많이 다르면 같은 질문으로 보지 않고 일반 경로로 갑니다.
- 판별 과정 그림: [backend/graph_diagram.py](../backend/graph_diagram.py)가 LangGraph `draw_mermaid()`에 지나간 경로를 표시해 `/chat/stream` 응답의 `trace.diagrams`에 넣고, 화면은 `st.mermaid_chart`로 그립니다. 외부로 전송하는 `draw_mermaid_png()`(mermaid.ink)는 쓰지 않습니다. `/chat`·`/classify` 응답에는 그림이 없습니다.
