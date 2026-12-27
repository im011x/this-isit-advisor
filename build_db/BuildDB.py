"""This ISIT Advisor — BuildDB.py 다층 로컬 인덱스 빌더 (선행 빌드)

manifest.json 기반 표준 데이터 팩을 검증·소비해 Advisor 전용 로컬 인덱스를 만든다.
  Layer 1  SQLite 정형 DB  : 용어 사전·기준 메타·근거 원장·청크 원문·그림 HITL 큐·빌드 이력
  Layer 2  Dense 벡터      : ChromaDB 단일 컬렉션(미설치 시 numpy) + 강제 프리셋 필터
  Layer 3  BM25            : kiwipiepy 형태소(미설치 시 정규식) 키워드 인덱스

실행 예시 (작업 디렉터리: apps/advisor)
  python build_db/BuildDB.py --pack-dir data/pack/KISA_2025.2 --out-dir vectorstore \
      --embed-backend ollama --embed-model bge-m3 --verify
  python build_db/BuildDB.py --pack-dir data/pack/KISA_2025.2 --out-dir tmp_ci_store \
      --embed-backend mock-deterministic --vector-backend numpy --verify
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from build_db import INDEX_DB_NAME  # noqa: E402
from build_db.embedder import make_embedder  # noqa: E402
from build_db.figure_indexer import render_queue_thumbnails  # noqa: E402
from build_db.local_index import (  # noqa: E402
    BM25_FILE,
    LocalIndex,
    bundle_version_for,
    rebuild_bm25,
    write_local_manifest,
)
from build_db.pack_loader import StandardPack, load_pack  # noqa: E402
from build_db.records import criteria_record, raw_record, text_sha, vector_meta  # noqa: E402
from build_db.sqlite_store import IndexDB, utc_now  # noqa: E402
from build_db.tokenizer import get_tokenizer  # noqa: E402
from build_db.vector_store import collection_name, open_vector_store  # noqa: E402


class BuildError(RuntimeError):
    pass


def _print(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [BuildDB] {msg}", flush=True)


def _wipe_vectors(out_dir: Path, name: str) -> None:
    shutil.rmtree(out_dir / "chroma", ignore_errors=True)
    for suffix in (".vectors.npy", ".vectors.json"):
        (out_dir / f"{name}{suffix}").unlink(missing_ok=True)
    (out_dir / BM25_FILE).unlink(missing_ok=True)


def _load_sqlite(db: IndexDB, pack: StandardPack, records: list[dict[str, Any]]) -> None:
    """Layer 1 적재. 팩 유래 데이터는 교체하고, 로컬 HITL 결과(그림 큐 검토·그림 청크)는 보존한다."""
    docs_legal = {d.get("doc_id"): d.get("legal_status") for d in pack.documents}
    with db.connect() as conn:
        conn.execute("DELETE FROM terms_dict")
        conn.execute("DELETE FROM criteria_meta")
        conn.execute("DELETE FROM evidence_catalog")
        conn.execute("DELETE FROM chunks WHERE doc_type != 'figure'")

        conn.executemany(
            """INSERT INTO terms_dict(term_key, term, term_norm, polarity, grade, status, criterion_id, criterion_name,
               category, it_judgment, is_judgment, source_doc, source_loc, version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (t["term_key"], t["term"], t["term_norm"], t["polarity"], t.get("grade"), t.get("status"),
                 t["criterion_id"], t.get("criterion_name"), t.get("category"), t.get("it_judgment"),
                 t.get("is_judgment"), t.get("source_doc"), t.get("source_loc"), t.get("version"))
                for t in pack.terms
            ],
        )
        conn.executemany(
            "INSERT INTO criteria_meta(criterion_id, chunk_id, version, data_json) VALUES (?,?,?,?)",
            [
                (c["criterion_id"], c["chunk_id"], c["version"],
                 json.dumps({k: v for k, v in c.items() if k != "text"}, ensure_ascii=False))
                for c in pack.criteria
            ],
        )
        conn.executemany(
            "INSERT INTO evidence_catalog(evd_code, doc_id, doc_type, legal_status, data_json) VALUES (?,?,?,?,?)",
            [
                (e["evd_code"], e.get("doc_id"), e.get("doc_type"), e.get("legal_status"),
                 json.dumps(e, ensure_ascii=False))
                for e in pack.evidence
            ],
        )
        conn.executemany(
            """INSERT OR REPLACE INTO chunks(chunk_id, doc_id, doc_type, legal_status, evd_code, criterion_id, version,
               hitl_status, page, source_label, text, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (r["chunk_id"], r.get("doc_id"), r["doc_type"], r.get("legal_status"), r.get("evd_code"),
                 r.get("criterion_id"), r.get("version"), r.get("hitl_status"), r.get("page"),
                 r["source_label"], r["text"], json.dumps(r["meta"], ensure_ascii=False))
                for r in records
            ],
        )
        conn.executemany(
            """INSERT OR IGNORE INTO figure_hitl_queue(evd_code, doc_id, legal_status, page, section, figure_type,
               reason, suggested_caption, approved_caption, structure_summary, keywords_json, thumbnail_path,
               hitl_status, reviewer, reviewed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (f["evd_code"], f.get("doc_id"), docs_legal.get(f.get("doc_id")), f.get("page"), f.get("section"),
                 f.get("figure_type"), f.get("reason"), f.get("suggested_caption"), "", "", "[]",
                 f.get("source_thumbnail"), f.get("hitl_status") or "pending", f.get("reviewer"), f.get("reviewed_at"))
                for f in pack.figures
            ],
        )
        db.set_state("documents_json", json.dumps(pack.documents, ensure_ascii=False), conn=conn)


def build_index(
    pack_dir: str | Path,
    out_dir: str | Path,
    embed_backend: str | None = None,
    embed_model: str | None = None,
    vector_backend: str | None = None,
    tokenizer: str | None = None,
    rebuild: bool = False,
    render_figures: bool = False,
    pdf_dir: str | Path | None = None,
    log: Callable[[str], None] = _print,
) -> dict[str, Any]:
    """표준 팩 → 다층 로컬 인덱스. 같은 입력으로 반복 실행해도 건수가 늘지 않는다(멱등)."""
    started = time.perf_counter()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    pack = load_pack(pack_dir)
    log(f"팩 검증 완료: {pack.pack_id} criteria {pack.criteria_version} (chunks_sha256={pack.chunks_sha256[:12]}…)")

    embedder = make_embedder(embed_backend, embed_model)
    tok = get_tokenizer(tokenizer)
    name = collection_name(pack.pack_id)
    db = IndexDB(out / INDEX_DB_NAME)
    last = db.last_build()

    if last and not rebuild:
        if (last["embed_backend"], last["embed_model"]) != (embedder.backend, embedder.model):
            raise BuildError(
                f"임베딩 모델 변경 감지: {last['embed_backend']}/{last['embed_model']} → "
                f"{embedder.backend}/{embedder.model}. 벡터 공간이 달라지므로 --rebuild로 다시 빌드하세요."
            )
    if rebuild:
        log("--rebuild: 벡터·BM25 인덱스를 지우고 다시 만듭니다 (그림 HITL 승인 이력은 보존).")
        _wipe_vectors(out, name)

    vectors = open_vector_store(out, name, vector_backend if vector_backend else (last or {}).get("vector_backend"))
    if last and not rebuild and last["vector_backend"] != vectors.backend:
        raise BuildError(f"벡터 백엔드 변경 감지: {last['vector_backend']} → {vectors.backend}. --rebuild가 필요합니다.")

    records = [criteria_record(c, pack.documents) for c in pack.criteria]
    raw_records = [r for r in (raw_record(c, pack.documents) for c in pack.rag_chunks) if r]
    records.extend(raw_records)
    skipped_raw = len(pack.rag_chunks) - len(raw_records)

    if render_figures:
        pdf_root = Path(pdf_dir) if pdf_dir else Path(pack_dir).resolve().parent.parent / "raw"
        thumbs = render_queue_thumbnails(pack.figures, pack.documents, pdf_root, out)
        for fig in pack.figures:
            if fig["evd_code"] in thumbs:
                fig["source_thumbnail"] = thumbs[fig["evd_code"]]
        log(f"그림 썸네일 {len(thumbs)}건 렌더링 (fitz 필요)")

    _load_sqlite(db, pack, records)
    all_records = db.all_chunks()
    log(f"Layer 1 SQLite 적재: 용어 {len(pack.terms)} · 기준 {len(pack.criteria)} · 근거 {len(pack.evidence)} "
        f"· 원문 {len(raw_records)}(그림 자리표시 {skipped_raw}건 제외) · 그림 큐 {len(pack.figures)}")

    existing = vectors.existing_hashes()
    todo = [r for r in all_records if existing.get(r["chunk_id"]) != text_sha(r["text"])]
    embed_started = time.perf_counter()
    dim = int((last or {}).get("embed_dim") or 0)
    for i in range(0, len(todo), 64):
        batch = todo[i:i + 64]
        embs = embedder.embed([r["text"] for r in batch])
        dim = len(embs[0]) if embs else dim
        vectors.upsert([r["chunk_id"] for r in batch], embs, [vector_meta(r) for r in batch], [r["text"] for r in batch])
    if not dim and all_records:
        dim = len(embedder.embed([all_records[0]["text"]])[0])
    current_ids = {r["chunk_id"] for r in all_records}
    orphans = [cid for cid in vectors.all_ids() if cid not in current_ids]
    removed = vectors.delete_ids(orphans)
    gc_removed = vectors.gc_old_criteria(pack.criteria_version)
    log(f"Layer 2 벡터({vectors.backend}, {embedder.backend}/{embedder.model}, dim={dim}): "
        f"신규·변경 {len(todo)}건 임베딩 ({time.perf_counter() - embed_started:.1f}초), "
        f"고아 {removed}건·구버전 기준 {gc_removed}건 삭제 → 총 {vectors.count()}건")

    bm25 = rebuild_bm25(out, db, tok.name)
    log(f"Layer 3 BM25({bm25.tokenizer}): 문서 {len(bm25.ids)}건 · 어휘 {len(bm25.df)}개")

    revision = int(db.get_state("hitl_revision", "0") or 0)
    bundle = bundle_version_for(pack.criteria_version, revision)
    counts = db.counts()
    counts["vectors"] = vectors.count()
    counts["bm25_docs"] = len(bm25.ids)
    counts["raw_skipped_placeholders"] = skipped_raw
    with db.connect() as conn:
        conn.execute(
            """INSERT INTO build_runs(pack_id, criteria_version, chunks_sha256, terms_sha256, embed_backend, embed_model,
               embed_dim, vector_backend, tokenizer, counts_json, built_at, bundle_version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (pack.pack_id, pack.criteria_version, pack.chunks_sha256, pack.terms_sha256, embedder.backend,
             embedder.model, dim, vectors.backend, bm25.tokenizer, json.dumps(counts), utc_now(), bundle),
        )
        db.set_state("bundle_version", bundle, conn=conn)
        db.set_state("hitl_revision", str(revision), conn=conn)
    manifest = write_local_manifest(out, db, {"base_manifest_updated_at": pack.manifest.get("updated_at")})
    elapsed = time.perf_counter() - started
    log(f"빌드 완료: bundle_version={bundle} ({elapsed:.1f}초) → {out}")
    return {"out_dir": str(out), "bundle_version": bundle, "counts": counts, "seconds": round(elapsed, 2),
            "embed_backend": embedder.backend, "embed_model": embedder.model, "vector_backend": vectors.backend,
            "tokenizer": bm25.tokenizer, "manifest": manifest}


def index_is_current(out_dir: str | Path, pack_dir: str | Path) -> bool:
    """인덱스가 현재 팩(해시·버전)으로 만들어졌는지 확인한다."""
    db_path = Path(out_dir) / INDEX_DB_NAME
    if not db_path.exists() or not (Path(out_dir) / BM25_FILE).exists():
        return False
    from build_db.pack_loader import current_release, read_manifest

    manifest = read_manifest(pack_dir)
    rel = current_release(manifest)
    last = IndexDB(db_path).last_build()
    return bool(
        last
        and last["pack_id"] == manifest.get("pack_id")
        and last["criteria_version"] == manifest["criteria"]["current_version"]
        and last["chunks_sha256"] == rel.get("chunks_sha256")
        and last["terms_sha256"] == rel.get("terms_sha256")
    )


# ---------------------------------------------------------------- --verify 완료 기준 8종
def verify_index(out_dir: str | Path, pack_dir: str | Path, log: Callable[[str], None] = _print) -> list[dict[str, Any]]:
    pack = load_pack(pack_dir)  # 1) 해시 불일치 시 여기서 예외
    index = LocalIndex(out_dir)
    db_counts = index.db.counts()
    results: list[dict[str, Any]] = []

    def check(no: int, name: str, ok: bool, detail: str) -> None:
        results.append({"no": no, "name": name, "ok": bool(ok), "detail": detail})
        log(f"  [{'통과' if ok else '실패'}] {no}. {name} — {detail}")

    log("완료 기준 자동 검증 시작")
    check(1, "무결성 검증", True, f"chunks/terms SHA-256 = manifest ({pack.chunks_sha256[:12]}…)")

    raw_expected = sum(1 for c in pack.rag_chunks if raw_record(c, pack.documents))
    expected = {
        "criteria": len(pack.criteria), "chunks_criteria": len(pack.criteria), "terms": len(pack.terms),
        "evidence": len(pack.evidence), "figure_queue": len(pack.figures),
    }
    mismatch = {k: (db_counts[k], v) for k, v in expected.items() if db_counts[k] != v}
    raw_actual = db_counts["chunks_total"] - db_counts["chunks_criteria"] - db_counts["chunks_figure"]
    if raw_actual != raw_expected:
        mismatch["chunks_raw"] = (raw_actual, raw_expected)
    check(2, "적재 건수 일치", not mismatch,
          f"기준 {db_counts['criteria']} · 용어 {db_counts['terms']} · 근거 {db_counts['evidence']} · "
          f"원문 {raw_actual} · 그림 큐 {db_counts['figure_queue']}" + (f" / 불일치 {mismatch}" if mismatch else ""))

    vec_count = index.vectors.count()
    check(3, "멱등성(중복 없음)", vec_count == db_counts["chunks_total"] == len(index.bm25.ids),
          f"SQLite 청크 {db_counts['chunks_total']} = 벡터 {vec_count} = BM25 {len(index.bm25.ids)}")

    stale = index.vectors.stale_criteria_count(pack.criteria_version)
    check(4, "구버전 기준 정리(GC)", stale == 0, f"current_version={pack.criteria_version} 외 judgment_rule 벡터 {stale}건")

    aeo_chunk = index.criteria_chunk_ids.get("EX-017")
    if aeo_chunk and "EVD-FAQ-2025-Q076" in index.evidence:
        hits = index.search(["AEO 비용은 IT·IS 투자에 포함되나요?"], "with_criteria", top_k=3)
        ids = [h["chunk_id"] for h in hits]
        check(5, "핵심 질의 검증(AEO)", aeo_chunk in ids and "EVD-FAQ-2025-Q076" in ids, f"Top-3 = {ids}")
    else:
        check(5, "핵심 질의 검증(AEO)", True, "팩에 EX-017/Q076이 없어 생략")

    aeo_terms = [t for t in index.terms if t["term_norm"] == "aeo"]
    multi: dict[str, set[str]] = {}
    for t in index.terms:
        multi.setdefault(t["term_norm"], set()).add(t["criterion_id"])
    multi_terms = {k: v for k, v in multi.items() if len(v) > 1}
    cctv = multi.get("cctv", set())
    check(6, "용어 사전 정확 매칭", bool(aeo_terms) and aeo_terms[0]["criterion_id"] == "EX-017" and len(cctv) >= 2,
          f"AEO → {[t['criterion_id'] for t in aeo_terms]}, 다중 매칭 용어 {len(multi_terms)}건 (CCTV → {sorted(cctv)})")

    leaks = []
    for q in ("정보보호 공시 의무 대상", "CCTV 정보보호 투자 인정", "회계 정합성 시산표", "AEO 인증 비용"):
        for h in index.search([q], "official_only", top_k=10):
            if h["doc_type"] == "judgment_rule" or h["legal_status"] != "current":
                leaks.append(h["chunk_id"])
    check(7, "필터 격리 보장(official_only)", not leaks, f"자체 기준·참고자료 노출 {len(leaks)}건")

    tmp = Path(tempfile.mkdtemp(prefix="advisor_verify_"))
    try:
        copy_dir = tmp / "index"
        shutil.copytree(out_dir, copy_dir)
        copy = LocalIndex(copy_dir)
        target = next(iter(sorted(copy.figures)), None)
        if target:
            before = copy.bundle_version
            copy.upsert_figure(target, "검증용 캡션 시험그림키워드", "열: 구분 | 예시", ["시험그림키워드"], "verify", "approved")
            found = any(h["chunk_id"] == target for h in copy.search(["시험그림키워드"], "with_reference", top_k=5))
            check(8, "그림 HITL 증분 갱신", found and copy.bundle_version != before,
                  f"{target} 승인 후 검색 {'성공' if found else '실패'}, 번들 {before} → {copy.bundle_version} (임시 사본)")
        else:
            check(8, "그림 HITL 증분 갱신", True, "그림 큐가 비어 있어 생략")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    passed = sum(1 for r in results if r["ok"])
    log(f"검증 결과: {passed}/{len(results)} 통과")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="This ISIT Advisor 다층 로컬 인덱스 빌더")
    parser.add_argument("--pack-dir", required=True, help="표준 데이터 팩 폴더 (manifest.json 위치)")
    parser.add_argument("--out-dir", default="vectorstore", help="인덱스 출력 폴더 (Docker 볼륨)")
    parser.add_argument("--embed-backend", default=None, help="ollama | mock-deterministic | auto")
    parser.add_argument("--embed-model", default=None, help="예: bge-m3")
    parser.add_argument("--vector-backend", default=None, help="auto | chroma | numpy")
    parser.add_argument("--tokenizer", default=None, help="auto | kiwi | regex")
    parser.add_argument("--rebuild", action="store_true", help="벡터·BM25를 지우고 다시 빌드 (모델 변경 시 필수)")
    parser.add_argument("--render-figures", action="store_true", help="그림 큐 페이지 PNG 썸네일 생성 (PyMuPDF 필요)")
    parser.add_argument("--pdf-dir", default=None, help="원본 PDF 폴더 (기본: <pack-dir>/../../raw)")
    parser.add_argument("--verify", action="store_true", help="빌드 후 완료 기준 8종 자동 검증")
    parser.add_argument("--verify-only", action="store_true", help="빌드 없이 기존 인덱스만 검증")
    args = parser.parse_args(argv)

    try:
        if not args.verify_only:
            build_index(args.pack_dir, args.out_dir, args.embed_backend, args.embed_model, args.vector_backend,
                        args.tokenizer, args.rebuild, args.render_figures, args.pdf_dir)
        if args.verify or args.verify_only:
            results = verify_index(args.out_dir, args.pack_dir)
            return 0 if all(r["ok"] for r in results) else 2
        return 0
    except Exception as exc:
        _print(f"[중단] {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
