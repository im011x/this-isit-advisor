"""테스트 공통 환경 (모든 테스트 모듈이 가장 먼저 import).

- 외부 모델·네트워크 없이 결정론적으로 동작하도록 고정한다.
  USE_LOCAL_LLM=false · 임베딩=mock-deterministic · 벡터=numpy · 토크나이저=regex
- 인덱스는 세션 임시 폴더에 data/pack/KISA_2025.2로부터 자동 빌드된다 (실제 데이터 팩 사용, 시드 없음).
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ADVISOR_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ADVISOR_ROOT / "backend"
PACK_DIR = ADVISOR_ROOT / "data" / "pack" / "KISA_2025.2"
# 팩의 현재 기준 버전. 기준표가 새 버전으로 바뀌어도 테스트를 고치지 않도록 manifest에서 읽는다
CRITERIA_VERSION = json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))["criteria"]["current_version"]

_TMP = Path(tempfile.mkdtemp(prefix="advisor_tests_"))
atexit.register(shutil.rmtree, _TMP, True)

os.environ["USE_LOCAL_LLM"] = "false"
os.environ.setdefault("ADVISOR_EMBED_BACKEND", "mock-deterministic")
os.environ.setdefault("ADVISOR_VECTOR_BACKEND", "numpy")
os.environ.setdefault("ADVISOR_TOKENIZER", "regex")
os.environ.setdefault("VECTORSTORE_DIR", str(_TMP / "vectorstore"))
os.environ.setdefault("SQLITE_PATH", str(_TMP / "advisor_local.sqlite3"))
os.environ.setdefault("ADVISOR_PACK_DIR", str(PACK_DIR))

for path in (str(ADVISOR_ROOT), str(BACKEND_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


def temp_dir(name: str) -> Path:
    path = _TMP / name
    path.mkdir(parents=True, exist_ok=True)
    return path
