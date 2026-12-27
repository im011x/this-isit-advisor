"""Layer 2 — Dense 벡터 저장소 (vector_store.py).

- ChromaVectorStore: chromadb PersistentClient 단일 컬렉션 (설계 확정안)
- NumpyVectorStore : chromadb 미설치 환경(CI·경량 PC)용 동일 인터페이스 로컬 저장소
두 구현 모두 chunk_id 멱등 upsert, 강제 프리셋 필터, 구버전 judgment_rule 삭제(GC)를 지원한다.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from build_db.presets import chroma_where, matches_preset

FILTER_META_KEYS = ("doc_type", "legal_status", "hitl_status", "version", "doc_id", "criterion_id", "evd_code")


def collection_name(pack_id: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", pack_id.lower()).strip("_") or "advisor"


def sanitize_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """ChromaDB 메타데이터 제약(문자열·숫자·불리언만, None 불가)에 맞춘다."""
    clean: dict[str, Any] = {}
    for key, value in meta.items():
        if value is None:
            if key in FILTER_META_KEYS:
                clean[key] = ""
            continue
        if isinstance(value, (list, tuple)):
            if value:
                clean[key] = ";".join(str(v) for v in value)
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
    return clean


class NumpyVectorStore:
    backend = "numpy"

    def __init__(self, directory: str | Path, name: str) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self._vec_path = self.dir / f"{name}.vectors.npy"
        self._meta_path = self.dir / f"{name}.vectors.json"
        self.ids: list[str] = []
        self.metas: list[dict[str, Any]] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)
        if self._vec_path.exists() and self._meta_path.exists():
            self.matrix = np.load(self._vec_path)
            data = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self.ids = data["ids"]
            self.metas = data["metas"]

    def _save(self) -> None:
        np.save(self._vec_path, self.matrix)
        self._meta_path.write_text(json.dumps({"ids": self.ids, "metas": self.metas}, ensure_ascii=False), encoding="utf-8")

    def upsert(self, ids: list[str], embeddings: list[list[float]], metas: list[dict[str, Any]], documents: list[str]) -> None:
        if not ids:
            return
        new = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(new, axis=1, keepdims=True)
        new = new / np.where(norms == 0, 1.0, norms)
        if self.matrix.size == 0:
            self.matrix = np.zeros((0, new.shape[1]), dtype=np.float32)
        if self.matrix.shape[1] != new.shape[1]:
            raise ValueError(f"벡터 차원 불일치: 저장소 {self.matrix.shape[1]} / 입력 {new.shape[1]} (--rebuild 필요)")
        position = {cid: i for i, cid in enumerate(self.ids)}
        append_rows, append_ids, append_metas = [], [], []
        for row, cid, meta in zip(new, ids, metas):
            clean = sanitize_meta(meta)
            if cid in position:
                self.matrix[position[cid]] = row
                self.metas[position[cid]] = clean
            else:
                append_rows.append(row)
                append_ids.append(cid)
                append_metas.append(clean)
        if append_rows:
            self.matrix = np.vstack([self.matrix, np.asarray(append_rows, dtype=np.float32)])
            self.ids.extend(append_ids)
            self.metas.extend(append_metas)
        self._save()

    def delete_ids(self, ids: list[str]) -> int:
        drop = set(ids)
        keep = [i for i, cid in enumerate(self.ids) if cid not in drop]
        removed = len(self.ids) - len(keep)
        if removed:
            self.matrix = self.matrix[keep] if keep else np.zeros((0, self.matrix.shape[1]), dtype=np.float32)
            self.ids = [self.ids[i] for i in keep]
            self.metas = [self.metas[i] for i in keep]
            self._save()
        return removed

    def gc_old_criteria(self, current_version: str) -> int:
        stale = [
            cid for cid, meta in zip(self.ids, self.metas)
            if meta.get("doc_type") == "judgment_rule" and meta.get("version") != current_version
        ]
        return self.delete_ids(stale)

    def stale_criteria_count(self, current_version: str) -> int:
        return sum(
            1 for meta in self.metas if meta.get("doc_type") == "judgment_rule" and meta.get("version") != current_version
        )

    def query(self, embedding: list[float], n: int, preset: str) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        q = np.asarray(embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self.matrix @ q
        allowed = [i for i, meta in enumerate(self.metas) if matches_preset(meta, preset)]
        allowed.sort(key=lambda i: float(scores[i]), reverse=True)
        return [(self.ids[i], float(scores[i])) for i in allowed[:n]]

    def count(self) -> int:
        return len(self.ids)

    def all_ids(self) -> list[str]:
        return list(self.ids)

    def existing_hashes(self) -> dict[str, str]:
        return {cid: str(meta.get("text_sha", "")) for cid, meta in zip(self.ids, self.metas)}


class ChromaVectorStore:
    backend = "chroma"

    def __init__(self, directory: str | Path, name: str) -> None:
        import chromadb

        self.dir = Path(directory) / "chroma"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self._client = chromadb.PersistentClient(path=str(self.dir))
        self._col = self._client.get_or_create_collection(
            name=name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, ids: list[str], embeddings: list[list[float]], metas: list[dict[str, Any]], documents: list[str]) -> None:
        for i in range(0, len(ids), 256):
            self._col.upsert(
                ids=ids[i:i + 256],
                embeddings=embeddings[i:i + 256],
                metadatas=[sanitize_meta(m) for m in metas[i:i + 256]],
                documents=documents[i:i + 256],
            )

    def delete_ids(self, ids: list[str]) -> int:
        if ids:
            self._col.delete(ids=ids)
        return len(ids)

    def gc_old_criteria(self, current_version: str) -> int:
        where = {"$and": [{"doc_type": "judgment_rule"}, {"version": {"$ne": current_version}}]}
        stale = self._col.get(where=where, include=[])["ids"]
        return self.delete_ids(stale)

    def stale_criteria_count(self, current_version: str) -> int:
        where = {"$and": [{"doc_type": "judgment_rule"}, {"version": {"$ne": current_version}}]}
        return len(self._col.get(where=where, include=[])["ids"])

    def query(self, embedding: list[float], n: int, preset: str) -> list[tuple[str, float]]:
        if self._col.count() == 0:
            return []
        res = self._col.query(query_embeddings=[embedding], n_results=n, where=chroma_where(preset), include=["distances"])
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        return [(cid, 1.0 - float(d)) for cid, d in zip(ids, dists)]

    def count(self) -> int:
        return int(self._col.count())

    def all_ids(self) -> list[str]:
        return list(self._col.get(include=[])["ids"])

    def existing_hashes(self) -> dict[str, str]:
        got = self._col.get(include=["metadatas"])
        return {cid: str((meta or {}).get("text_sha", "")) for cid, meta in zip(got["ids"], got["metadatas"])}


def chroma_available() -> bool:
    try:
        import chromadb  # noqa: F401

        return True
    except Exception:
        return False


def open_vector_store(directory: str | Path, name: str, backend: str | None = None):
    """backend: auto | chroma | numpy. auto는 chromadb가 설치되어 있으면 chroma를 쓴다."""
    backend = (backend or os.environ.get("ADVISOR_VECTOR_BACKEND", "auto")).lower()
    if backend == "chroma" or (backend == "auto" and chroma_available()):
        return ChromaVectorStore(directory, name)
    if backend in ("auto", "numpy"):
        return NumpyVectorStore(directory, name)
    raise ValueError(f"알 수 없는 벡터 백엔드: {backend}")
