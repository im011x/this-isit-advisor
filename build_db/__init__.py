"""This ISIT Advisor 선행 빌드 패키지 (build_db).

manifest.json 기반 표준 데이터 팩을 검증·소비해 다층 로컬 인덱스를 만든다.
  - Layer 1: SQLite 정형 사전 (용어·기준·근거 원장·그림 HITL 큐·빌드 이력)
  - Layer 2: Dense 벡터 (ChromaDB, 미설치 시 numpy 로컬 저장소)
  - Layer 3: BM25 키워드 인덱스 (kiwipiepy 형태소, 미설치 시 정규식+글자 bigram)
"""

INDEX_DB_NAME = "advisor_index.sqlite"
LOCAL_MANIFEST_NAME = "manifest.local.json"
