"""Layer 3 — BM25 키워드 인덱스 (bm25_store.py, 외부 패키지 불필요).

AEO·HSM·SIEM·DRM·UTM·사용권자산 같은 짧은 약어·회계 계정명을 Dense 벡터가 놓치지 않도록
형태소/정규식 토큰 기반 BM25(Okapi)로 보완한다. 결과는 Dense와 RRF로 결합한다.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from build_db.presets import matches_preset

K1 = 1.5
B = 0.75


class BM25Index:
    def __init__(self) -> None:
        self.tokenizer = "regex"
        self.ids: list[str] = []
        self.metas: list[dict[str, Any]] = []
        self.doc_len: list[int] = []
        self.avgdl = 0.0
        self.df: dict[str, int] = {}
        self.postings: dict[str, list[list[int]]] = {}

    @classmethod
    def build(cls, docs: list[tuple[str, list[str], dict[str, Any]]], tokenizer_name: str) -> "BM25Index":
        index = cls()
        index.tokenizer = tokenizer_name
        for doc_idx, (chunk_id, tokens, meta) in enumerate(docs):
            index.ids.append(chunk_id)
            index.metas.append({k: meta.get(k) for k in ("doc_type", "legal_status", "hitl_status")})
            index.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                index.postings.setdefault(term, []).append([doc_idx, tf])
        index.df = {term: len(plist) for term, plist in index.postings.items()}
        index.avgdl = (sum(index.doc_len) / len(index.doc_len)) if index.doc_len else 0.0
        return index

    def search(self, query_tokens: list[str], n: int, preset: str) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        total = len(self.ids)
        scores: dict[int, float] = {}
        for term in dict.fromkeys(query_tokens):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = math.log(1.0 + (total - len(plist) + 0.5) / (len(plist) + 0.5))
            for doc_idx, tf in plist:
                denom = tf + K1 * (1 - B + B * self.doc_len[doc_idx] / (self.avgdl or 1.0))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * tf * (K1 + 1) / denom
        ranked = sorted(
            (i for i in scores if matches_preset(self.metas[i], preset)), key=lambda i: scores[i], reverse=True
        )
        return [(self.ids[i], round(scores[i], 6)) for i in ranked[:n]]

    def save(self, path: str | Path) -> None:
        data = {
            "tokenizer": self.tokenizer,
            "ids": self.ids,
            "metas": self.metas,
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
            "postings": self.postings,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls()
        index.tokenizer = data["tokenizer"]
        index.ids = data["ids"]
        index.metas = data["metas"]
        index.doc_len = data["doc_len"]
        index.avgdl = data["avgdl"]
        index.postings = data["postings"]
        index.df = {term: len(plist) for term, plist in index.postings.items()}
        return index
