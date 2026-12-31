"""다층 로컬 인덱스 읽기·증분 갱신 API (local_index.py).

BuildDB.py가 만든 인덱스 폴더를 열어 Advisor 백엔드가 사용한다.
  - Layer 1 조회 : 용어 사전·기준 메타·근거 원장·그림 HITL 큐 (메모리 적재, SQLite 영속)
  - Layer 2+3 검색: Dense(Chroma/numpy) + BM25 → RRF(k=60) 결합, 강제 프리셋 필터
  - S-05 증분 갱신: 그림 1건 승인 → SQLite·벡터·BM25 부분 반영 → 로컬 번들 버전 +1
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from build_db import INDEX_DB_NAME, LOCAL_MANIFEST_NAME
from build_db.bm25_store import BM25Index
from build_db.embedder import embedder_for_run
from build_db.figure_indexer import figure_chunk_text
from build_db.presets import matches_preset, normalize_preset
from build_db.records import bm25_text, figure_record, vector_meta
from build_db.sqlite_store import IndexDB, utc_now
from build_db.term_matcher import match_terms, resolve_candidates
from build_db.tokenizer import get_tokenizer
from build_db.vector_store import collection_name, open_vector_store

log = logging.getLogger("advisor.index")

BM25_FILE = "bm25_index.json"
RRF_K = 60


class IndexNotBuiltError(RuntimeError):
    pass


def bundle_version_for(criteria_version: str, revision: int) -> str:
    return f"{criteria_version}-h{revision}"


def write_local_manifest(index_dir: Path, db: IndexDB, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """팩 manifest를 고치지 않고, 인덱스 폴더에 로컬 overlay manifest를 쓴다."""
    run = db.last_build() or {}
    figures = db.all_figures()
    data = {
        "pack_id": run.get("pack_id"),
        "criteria_version": run.get("criteria_version"),
        "bundle_version": db.get_state("bundle_version"),
        "hitl_revision": int(db.get_state("hitl_revision", "0") or 0),
        "built_at": run.get("built_at"),
        "updated_at": utc_now(),
        "embed_backend": run.get("embed_backend"),
        "embed_model": run.get("embed_model"),
        "embed_dim": run.get("embed_dim"),
        "vector_backend": run.get("vector_backend"),
        "tokenizer": run.get("tokenizer"),
        "chunks_sha256": run.get("chunks_sha256"),
        "terms_sha256": run.get("terms_sha256"),
        "counts": db.counts(),
        "approved_figures": [f["evd_code"] for f in figures if f.get("hitl_status") in ("approved", "corrected")],
    }
    if extra:
        data.update(extra)
    (index_dir / LOCAL_MANIFEST_NAME).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def rebuild_bm25(index_dir: Path, db: IndexDB, tokenizer_name: str) -> BM25Index:
    tokenizer = get_tokenizer(tokenizer_name)
    docs = []
    for rec in db.all_chunks():
        docs.append((rec["chunk_id"], tokenizer(bm25_text(rec)), rec))
    index = BM25Index.build(docs, tokenizer.name)
    index.save(index_dir / BM25_FILE)
    return index


class LocalIndex:
    def __init__(self, index_dir: str | Path) -> None:
        self.dir = Path(index_dir)
        db_path = self.dir / INDEX_DB_NAME
        if not db_path.exists():
            raise IndexNotBuiltError(f"인덱스가 없습니다: {db_path} (python build_db/BuildDB.py 실행 필요)")
        self.db = IndexDB(db_path)
        run = self.db.last_build()
        if not run:
            raise IndexNotBuiltError("build_runs 이력이 없습니다. BuildDB.py를 먼저 실행하세요.")
        self.run = run
        self.pack_id = run["pack_id"]
        self.criteria_version = run["criteria_version"]
        self.vectors = open_vector_store(self.dir, collection_name(self.pack_id), run["vector_backend"])
        self.bm25 = BM25Index.load(self.dir / BM25_FILE)
        try:
            self.tokenize = get_tokenizer(self.bm25.tokenizer)
        except Exception:
            log.warning("BM25 토크나이저(%s)를 불러오지 못해 regex로 대체합니다.", self.bm25.tokenizer)
            self.tokenize = get_tokenizer("regex")
        self.embedder = embedder_for_run(run["embed_backend"], run["embed_model"])
        self.dense_enabled = True
        self.reload()

    # ------------------------------------------------------------ 메모리 적재
    def reload(self) -> None:
        self.terms = self.db.all_terms()
        self.criteria = {c["criterion_id"]: c for c in self.db.all_criteria()}
        self.evidence = {e["evd_code"]: e for e in self.db.all_evidence()}
        self.chunks = {c["chunk_id"]: c for c in self.db.all_chunks()}
        self.figures = {f["evd_code"]: f for f in self.db.all_figures()}
        self.criteria_chunk_ids = {c["criterion_id"]: c["chunk_id"] for c in self.criteria.values()}

    @property
    def bundle_version(self) -> str:
        return self.db.get_state("bundle_version") or bundle_version_for(self.criteria_version, 0)

    def local_manifest(self) -> dict[str, Any]:
        path = self.dir / LOCAL_MANIFEST_NAME
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return write_local_manifest(self.dir, self.db)

    # ------------------------------------------------------------ Layer 1 조회
    def match_terms(self, text: str) -> list[dict[str, Any]]:
        return match_terms(self.terms, text)

    def resolve(self, matched: list[dict[str, Any]]) -> dict[str, Any]:
        return resolve_candidates(matched, self.criteria)

    # ------------------------------------------------------------ Layer 2+3 하이브리드 검색
    def _dense(self, query: str, n: int, preset: str) -> list[tuple[str, float]]:
        if not self.dense_enabled:
            return []
        try:
            vec = self.embedder.embed([query])[0]
        except Exception as exc:
            self.dense_enabled = False
            log.warning("쿼리 임베딩 실패(%s): 이번 세션은 BM25만 사용합니다.", type(exc).__name__)
            return []
        return self.vectors.query(vec, n, preset)

    def search(
        self,
        queries: list[str],
        preset: str | None = None,
        top_k: int = 8,
        per_query: int = 20,
        term_text: str | None = None,
    ) -> list[dict[str, Any]]:
        """4단계 하이브리드 검색: ① 용어 사전 → ② BM25 + Dense → ③ EVD 원문 조인 → RRF(k=60) 결합 + 프리셋 재검증."""
        preset = normalize_preset(preset)
        fused: dict[str, float] = {}
        channels: dict[str, set[str]] = {}
        matched_queries: dict[str, list[str]] = {}

        def add(chunk_id: str, rank: int, channel: str, query_text: str = "") -> None:
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            channels.setdefault(chunk_id, set()).add(channel)
            if query_text:
                q_list = matched_queries.setdefault(chunk_id, [])
                if query_text not in q_list:
                    q_list.append(query_text)

        # ① Layer 1 용어 사전 우선: 매칭 기준 청크 + 그 기준의 공식 근거(EVD) 원문을 상위 후보로 올린다
        lookup_text = term_text if term_text is not None else (queries[0] if queries else "")
        if lookup_text:
            resolved = self.resolve(self.match_terms(lookup_text))
            for rank, cand in enumerate(resolved["candidates"]):
                if cand.get("chunk_id"):
                    add(cand["chunk_id"], rank, "term")
                for j, code in enumerate(cand["evd_codes"]):
                    if code in self.chunks:
                        add(code, rank + j + 1, "evd_join")

        # ② Layer 2+3 Dense + BM25
        for query in queries:
            if not query.strip():
                continue
            for name, hits in (
                ("bm25", self.bm25.search(self.tokenize(query), per_query, preset)),
                ("dense", self._dense(query, per_query, preset)),
            ):
                for rank, (chunk_id, _score) in enumerate(hits):
                    add(chunk_id, rank, name, query_text=query)

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        results: list[dict[str, Any]] = []
        top = ranked[0][1] if ranked else 1.0
        for chunk_id, score in ranked:
            rec = self.chunks.get(chunk_id)
            if not rec or not matches_preset(rec, preset):
                continue
            doc = self.chunk_doc(rec, score=round(score / top, 4))
            doc["rrf"] = round(score, 6)
            doc["channels"] = sorted(channels.get(chunk_id, set()))
            doc["matched_queries"] = matched_queries.get(chunk_id, [])
            doc["query"] = queries[0] if queries else ""
            results.append(doc)
            if len(results) >= top_k:
                break
        return results

    @staticmethod
    def chunk_doc(rec: dict[str, Any], score: float = 0.0) -> dict[str, Any]:
        return {
            "chunk_id": rec["chunk_id"],
            "evd_code": rec.get("evd_code") or "",
            "criterion_id": rec.get("criterion_id"),
            "content": rec["text"],
            "source": rec.get("source_label") or rec["chunk_id"],
            "doc_type": rec.get("doc_type"),
            "legal_status": rec.get("legal_status"),
            "hitl_status": rec.get("hitl_status") or "auto",
            "score": score,
        }

    # ------------------------------------------------------------ S-05 그림 HITL 증분 반영
    def upsert_figure(
        self,
        evd_code: str,
        caption: str,
        structure_summary: str = "",
        keywords: list[str] | None = None,
        reviewer: str = "admin",
        action: str = "corrected",
    ) -> dict[str, Any]:
        fig = self.figures.get(evd_code)
        if fig is None:
            raise KeyError(f"그림 검토 큐에 없는 코드입니다: {evd_code}")
        if not caption.strip():
            raise ValueError("승인 캡션이 비어 있습니다.")

        status = "approved" if action == "approved" else "corrected"
        kws = [k.strip() for k in (keywords or []) if k.strip()]
        now = utc_now()
        fig = dict(fig, approved_caption=caption.strip(), structure_summary=structure_summary.strip(),
                   keywords=kws, hitl_status=status, reviewer=reviewer, reviewed_at=now)
        text = figure_chunk_text(evd_code, fig.get("page"), fig["approved_caption"], fig["structure_summary"], kws)
        rec = figure_record(fig, text, self.run_documents())

        revision = int(self.db.get_state("hitl_revision", "0") or 0) + 1
        bundle = bundle_version_for(self.criteria_version, revision)
        with self.db.connect() as conn:
            conn.execute(
                """UPDATE figure_hitl_queue SET approved_caption = ?, structure_summary = ?, keywords_json = ?,
                   hitl_status = ?, reviewer = ?, reviewed_at = ? WHERE evd_code = ?""",
                (fig["approved_caption"], fig["structure_summary"], json.dumps(kws, ensure_ascii=False),
                 status, reviewer, now, evd_code),
            )
            conn.execute(
                """INSERT OR REPLACE INTO chunks(chunk_id, doc_id, doc_type, legal_status, evd_code, criterion_id,
                   version, hitl_status, page, source_label, text, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (rec["chunk_id"], rec["doc_id"], "figure", rec["legal_status"], evd_code, None, None, status,
                 rec["page"], rec["source_label"], text, json.dumps(rec["meta"], ensure_ascii=False)),
            )
            self.db.set_state("hitl_revision", str(revision), conn=conn)
            self.db.set_state("bundle_version", bundle, conn=conn)

        vector_indexed = False
        try:
            emb = self.embedder.embed([text])
            self.vectors.upsert([rec["chunk_id"]], emb, [vector_meta(rec)], [text])
            vector_indexed = True
        except Exception as exc:
            log.warning("그림 청크 벡터 반영 실패(%s): BM25에만 반영합니다.", type(exc).__name__)

        self.bm25 = rebuild_bm25(self.dir, self.db, self.bm25.tokenizer)
        write_local_manifest(self.dir, self.db)
        self.reload()
        out = dict(self.figures[evd_code])
        out.update({"bundle_version": bundle, "vector_indexed": vector_indexed})
        return out

    def run_documents(self) -> list[dict[str, Any]]:
        raw = self.db.get_state("documents_json")
        return json.loads(raw) if raw else []
