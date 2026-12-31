# 대화형 라우터 실행과 점검

기본 설정은 기존 채팅이다. 개발용 백엔드 프로세스에 INTENT_ROUTER_ENABLED=true를 설정하고 재시작한다. Compose에서는 .env 변경 후 백엔드와 프론트엔드를 다시 빌드해 실행한다. /health에서 intent_router를 확인한다. 세션은 프로세스 내 메모리에만 저장하므로 작업자 하나를 사용한다. 비활성화 시 false로 변경하고 백엔드를 재시작한 뒤 새 대화를 연다.

## 동작

1. 로그인 결과의 access_token을 Authorization 헤더에 Bearer 방식으로 전달해 POST /conversation을 호출한다.
2. /chat, /chat_async, /chat/stream 또는 /chat_stream에 같은 헤더와 question, conversation_id, 매 요청의 고유 request_id를 전송한다. filter_preset이 없으면 자동 선택한다. 대화 번호 없는 단건 요청과 /classify는 기존 동작을 유지한다.
3. pending 항목이 있으면 options 중 하나를 골라 새로운 요청에 pending_id와 choice를 전송한다. question에는 버튼 문구나 수정문을 넣는다. 질문 해석 승인과 도구 선택을 구분한다. action_results에서 개별 작업의 완료·제약을 확인한다.
4. DELETE /conversation/{id}로 종료한다. 유휴 만료 30분, 확인 만료 10분, 세션당 요청 1,000건, 응답 캐시 최근 16건이다. 요청 번호가 같고 본문이 다르면 거부한다.

## 검증

프로젝트 루트에서 Python 3.11 개발 의존성을 설치한 환경을 사용한다.

- python -m pytest -q tests
- python eval/ui_smoke.py
- python eval/router_smoke.py
- python eval/router_integration.py

첫 두 검사는 모델을 사용하지 않는다. 뒤 두 검사는 OLLAMA_URL의 로컬 모델에 가상 질문만 보낸다. 단독 분류 검사는 8초, 통합 검사는 30초의 HTTP 제한을 둔다. 실서비스 ROUTER_TIMEOUT의 기본값은 8초이고 0보다 크고 120 이하여야 한다. 시험 스크립트는 저장소 루트에서 별도 프로세스로 실행한다. 실제 서비스의 데이터베이스와 인덱스를 가리키는 SQLITE_PATH와 VECTORSTORE_DIR를 설정하지 않는다.

## 범위

가상 전표 조회는 선택 후에만 실행한다. 산술은 두 숫자의 사칙연산 한 개를 지원한다. 날씨와 환율은 가상 예시만 제공하며 실제 시세나 외부 호출은 없다. 파일 검증, 사내 담당자 디렉터리, 기업별 영구 선호는 연결하지 않았다. 검색 근거가 불충분하면 추가 조건을 요청한다. 상세한 성능 검증 전에는 기존 기본 경로를 유지한다.
