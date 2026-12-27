"""로컬 임베딩 추상화 (embedder.py) — 외부 상용 API 호출 금지.

- ollama            : 로컬/사내 Ollama 서버의 bge-m3 등 (POST /api/embed, truncate=False로 잘림 즉시 감지)
- mock-deterministic: CI·단위 테스트용 해시 기반 결정론적 임베더 (모델·네트워크 불필요)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.request
from typing import Protocol

from build_db.tokenizer import regex_tokens

MOCK_BACKEND = "mock-deterministic"
OLLAMA_BACKEND = "ollama"


class LocalEmbedder(Protocol):
    backend: str
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class MockEmbedder:
    """토큰 해시 기반 결정론적 bag-of-words 임베더 (의미 검색 품질 평가용이 아님)."""

    backend = MOCK_BACKEND

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model = f"hash-bow-{dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in regex_tokens(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OllamaEmbedder:
    """Ollama /api/embed 호출. num_ctx를 명시하고 truncate=False로 장문 잘림을 오류로 드러낸다."""

    backend = OLLAMA_BACKEND

    def __init__(self, model: str, base_url: str, num_ctx: int = 8192, batch_size: int = 16, timeout: float = 120.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.batch_size = batch_size
        self.timeout = timeout

    def _post(self, inputs: list[str]) -> list[list[float]]:
        body = json.dumps(
            {"model": self.model, "input": inputs, "truncate": False, "options": {"num_ctx": self.num_ctx}}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embed", data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vectors = data.get("embeddings") or []
        if len(vectors) != len(inputs):
            raise RuntimeError(f"Ollama 임베딩 응답 건수 불일치: 요청 {len(inputs)} / 응답 {len(vectors)}")
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._post(texts[i:i + self.batch_size]))
        return out

    def ping(self) -> bool:
        try:
            self._post(["ping"])
            return True
        except Exception:
            return False


def make_embedder(backend: str | None = None, model: str | None = None, base_url: str | None = None):
    """backend: ollama | mock-deterministic | auto(ollama 연결되면 ollama, 아니면 mock)."""
    backend = (backend or os.environ.get("ADVISOR_EMBED_BACKEND", "auto")).lower()
    model = model or os.environ.get("EMBEDDING_MODEL", "bge-m3")
    base_url = base_url or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    num_ctx = int(os.environ.get("ADVISOR_EMBED_NUM_CTX", "8192"))

    if backend in ("mock", MOCK_BACKEND):
        return MockEmbedder()
    if backend == OLLAMA_BACKEND:
        return OllamaEmbedder(model=model, base_url=base_url, num_ctx=num_ctx)
    if backend == "auto":
        use_llm = os.environ.get("USE_LOCAL_LLM", "true").lower() in ("1", "true", "yes", "on")
        if use_llm:
            candidate = OllamaEmbedder(model=model, base_url=base_url, num_ctx=num_ctx, timeout=10.0)
            if candidate.ping():
                candidate.timeout = 120.0
                return candidate
        return MockEmbedder()
    raise ValueError(f"알 수 없는 임베딩 백엔드: {backend}")


def embedder_for_run(backend: str, model: str):
    """빌드 이력(build_runs)에 기록된 임베더를 다시 만든다. 쿼리 임베딩은 반드시 같은 공간이어야 한다."""
    if backend == MOCK_BACKEND:
        dim = int(model.rsplit("-", 1)[-1]) if model.rsplit("-", 1)[-1].isdigit() else 256
        return MockEmbedder(dim=dim)
    return make_embedder(OLLAMA_BACKEND, model=model)
