"""용어 사전에 없는 품목의 유사 용어 판정 (semantic_match.py).

사전 용어를 임베딩해 두고, 질문의 품목과 가장 비슷한 용어 3개를 찾는다.
세 용어의 기준표 판정(IT/IS/NOT/GREY)이 모두 같고 유사도가 기준값 이상일 때만 그 판정을 제안한다.
하나라도 다르거나 유사도가 낮으면 None을 반환해 기존 GREY 보류 흐름을 따른다.
기준 청크 벡터는 긴 문서라 유사도 차이가 작으므로, 판정이 아니라 대표 기준을 고를 때만 쓴다.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Any

import numpy as np

from advisor_common import log_line
from build_db.embedder import MOCK_BACKEND
from build_db.term_matcher import judgment_label
from build_db.tokenizer import morphemes

SEMANTIC_ENABLED = os.environ.get("ADVISOR_SEMANTIC_JUDGE", "true").lower() in ("1", "true", "yes", "on")
SEMANTIC_TOP1_MIN = float(os.environ.get("ADVISOR_SEMANTIC_TOP1_MIN", "0.65"))
SEMANTIC_ALL_MIN = float(os.environ.get("ADVISOR_SEMANTIC_ALL_MIN", "0.60"))
NEIGHBORS = 3
SEMANTIC_CONFIDENCE = 0.6
EMBED_BATCH = 64

# 질문에서 품목만 남기기 위해 지우는 표현 (뒤에서부터 반복 제거)
_TAIL_RE = re.compile(
    r"(\s*(어떻게|무엇|뭔가요|알려\s*줘|알려\s*주세요|되나요|인가요|인지|여부|해당|제외|포함|인정|분류|판정|"
    r"구입비용|구매비용|설치비용|구입비|구매비|설치비|도입비|이용료|사용료|구입|구매|비용|요)|[\s?!.,])$"
)
_ASK_RE = re.compile(
    r"(은|는|이|가|을|를|도|의|로|으로)?\s*(IT\s*[·,/]?\s*IS|IT|IS|정보\s*기술|정보\s*보호)\s*"
    r"(부문|투자액|투자|자산|비용)?\s*(에|으로|로|인가|인지|해당|포함|인정|들어|잡|맞|여부|$).*$",
    re.IGNORECASE,
)
_PARTICLE_RE = re.compile(r"(?<=[가-힣A-Za-z0-9])(은|는|을|를|의|도)$")
_MULTI_RE = re.compile(r"([가-힣A-Za-z0-9](와|과)\s|\s및\s|[,/])")
_PRONOUN_RE = re.compile(r"^(이거|그거|저거|이것|그것|저것|이건|그건)")
# 경비 인력 용역은 "보안 용역"과 비슷하게 잡히지만 가이드라인 p.61의 제외 대상이라 추정하지 않는다
_GUARD_RE = re.compile(r"보안\s*경비|경비\s*(용역|인력|업무|업체|원)")
_VAGUE = {"물건", "비품", "잡비", "기타"}


def item_forms(question: str) -> list[str]:
    """질문에서 묻는 표현·조사·비용 접미를 하나씩 지운 단계별 결과 (마지막이 품목 표현)."""
    text = _ASK_RE.sub("", question.strip()).strip()
    forms = [text]
    while text:
        for pattern in (_TAIL_RE, _PARTICLE_RE):
            text = pattern.sub("", text).strip()
            if text != forms[-1]:
                forms.append(text)
                break
        else:
            break
    return forms


def extract_item(question: str) -> str:
    """질문에서 품목 표현만 남긴다. 품목을 하나로 특정할 수 없으면 빈 문자열을 반환한다."""
    text = item_forms(question)[-1]
    if _GUARD_RE.search(text):
        return ""
    if len(text) < 2 or len(text) > 30 or text in _VAGUE or _PRONOUN_RE.match(text) or _MULTI_RE.search(text):
        return ""
    return text


# 품목을 구별하지 못하는 말. 임베딩에서 빼야 '○○ 서비스'끼리 비슷해지는 일을 막는다.
# 수식어(보안·정보보호·전산 등)는 IT/IS를 가르는 단서라 빼거나 비중을 낮추지 않는다 (실험: 정확도 95% → 87%)
_STOPWORDS = {"서비스", "장비", "장치", "제품", "구입", "구매", "비용", "이용", "사용", "관련", "일반", "전용", "기타",
              "세트", "용", "비", "료"}


def content_text(text: str) -> str:
    """형태소 분석으로 불용어를 뺀 표현. 남는 말이 없거나 분석기가 없으면 원문을 그대로 쓴다."""
    kept = list(text)
    for token in morphemes(text) or ():
        if token.form in _STOPWORDS:
            kept[token.start:token.end] = " " * (token.end - token.start)
    return re.sub(r"\s+", " ", "".join(kept)).strip() or text


class SemanticTermMatcher:
    """사전 포함 용어의 임베딩을 메모리에 한 번만 만들어 재사용한다."""

    def __init__(self, index: Any) -> None:
        self.index = index
        self._lock = threading.Lock()
        self._groups: list[dict[str, Any]] = []
        self._matrix: np.ndarray | None = None

    @staticmethod
    def _unit(vectors: Any) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.where(norms == 0, 1.0, norms)

    def _embed(self, texts: list[str]) -> np.ndarray:
        embedder = self.index.embedder
        post = getattr(embedder, "_post", None)
        if post is None:
            return self._unit(embedder.embed(texts))
        out: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):  # 짧은 용어라 큰 묶음으로 보내 첫 질문 대기를 줄인다
            out.extend(post(texts[i:i + EMBED_BATCH]))
        return self._unit(out)

    def _load(self) -> np.ndarray:
        with self._lock:
            if self._matrix is None:
                groups: dict[str, dict[str, Any]] = {}
                for term in self.index.terms:
                    crit = self.index.criteria.get(term["criterion_id"])
                    if term.get("polarity") != "include" or not crit:
                        continue
                    group = groups.setdefault(term["term_norm"], {"term": term["term"], "labels": {}})
                    group["labels"][term["criterion_id"]] = judgment_label(crit.get("it_judgment"), crit.get("is_judgment"))
                self._groups = list(groups.values())
                self._matrix = self._embed([content_text(g["term"]) for g in self._groups])
                log_line(f"[semantic] 사전 용어 {len(self._groups)}개 임베딩 완료")
            return self._matrix

    def _representative(self, item: str, item_vec: np.ndarray, label: str, neighbors: list[dict[str, Any]], vetoed: set[str]) -> str:
        """대표 기준: ① 같은 판정의 기준 중 원문에 품목명이 있는 유일한 기준 → ② 이웃 과반의 기준 → ③ 문서 벡터가 가장 가까운 기준."""
        named = [
            cid for cid, crit in self.index.criteria.items()
            if cid not in vetoed
            and judgment_label(crit.get("it_judgment"), crit.get("is_judgment")) == label
            and item in (self.index.chunks.get(self.index.criteria_chunk_ids[cid]) or {}).get("text", "")
        ]
        if len(named) == 1:
            return named[0]
        votes: dict[str, int] = {}
        for n in neighbors:
            for cid in n["labels"]:
                votes[cid] = votes.get(cid, 0) + 1
        best = max(votes, key=lambda cid: votes[cid])
        if votes[best] * 2 > len(neighbors):
            return best
        by_chunk = {chunk_id: cid for cid, chunk_id in self.index.criteria_chunk_ids.items()}
        for chunk_id, _score in self.index.vectors.query(item_vec.tolist(), 100, "with_criteria"):
            cid = by_chunk.get(chunk_id)
            crit = self.index.criteria.get(cid) if cid else None
            if crit and cid not in vetoed and judgment_label(crit.get("it_judgment"), crit.get("is_judgment")) == label:
                return cid
        return best

    def match(self, question: str, vetoed: set[str] | None = None) -> dict[str, Any] | None:
        """상위 3개 용어의 판정이 일치하면 {item, label, criterion_id, neighbors}, 아니면 None."""
        item = extract_item(question)
        if not item:
            return None
        vetoed = vetoed or set()
        matrix = self._load()
        vec = self._embed([content_text(item)])[0]
        scores = matrix @ vec
        neighbors: list[dict[str, Any]] = []
        for i in np.argsort(-scores):
            group = self._groups[int(i)]
            if vetoed & set(group["labels"]):
                continue
            neighbors.append({**group, "score": round(float(scores[i]), 2), "raw": float(scores[i])})
            if len(neighbors) == NEIGHBORS:
                break
        if len(neighbors) < NEIGHBORS:
            return None
        labels = {label for n in neighbors for label in n["labels"].values()}
        if len(labels) != 1 or neighbors[0]["raw"] < SEMANTIC_TOP1_MIN or neighbors[-1]["raw"] < SEMANTIC_ALL_MIN:
            return None
        label = labels.pop()
        return {
            "item": item,
            "label": label,
            "criterion_id": self._representative(item, vec, label, neighbors, vetoed),
            "neighbors": [{"term": n["term"], "score": n["score"]} for n in neighbors],
        }


_matcher: SemanticTermMatcher | None = None


def find_semantic_match(store: Any, question: str, vetoed: set[str] | None = None) -> dict[str, Any] | None:
    """그래프에서 쓰는 진입점. mock 임베딩이거나 임베딩 호출에 실패하면 None(기존 보류 흐름)."""
    global _matcher
    if not SEMANTIC_ENABLED or store.index.embedder.backend == MOCK_BACKEND:
        return None
    if _matcher is None or _matcher.index is not store.index:
        _matcher = SemanticTermMatcher(store.index)
    try:
        return _matcher.match(question, vetoed)
    except Exception as exc:
        log_line(f"[semantic] 유사 용어 판정 생략({type(exc).__name__})")
        return None
