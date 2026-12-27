"""표준 데이터 팩 로더 (pack_loader.py).

규칙(criteria/CONSUMER_GUIDE.md):
  1. 파일 이름을 코드에 적지 않고 manifest.json에서 찾는다.
  2. 기준 청크·용어 사전의 SHA-256이 manifest 값과 다르면 즉시 중단한다(Fail-Fast).
  3. 팩 폴더는 읽기만 한다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class PackIntegrityError(RuntimeError):
    """팩 해시·건수·스키마가 계약과 다를 때 발생한다."""


@dataclass
class StandardPack:
    pack_dir: Path
    manifest: dict[str, Any]
    pack_id: str
    criteria_version: str
    chunks_sha256: str
    terms_sha256: str
    criteria: list[dict[str, Any]] = field(default_factory=list)
    terms: list[dict[str, Any]] = field(default_factory=list)
    rag_chunks: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    figures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def documents(self) -> list[dict[str, Any]]:
        return list(self.manifest.get("documents") or [])

    def document(self, doc_id: str) -> dict[str, Any]:
        for doc in self.documents:
            if doc.get("doc_id") == doc_id:
                return doc
        return {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _artifact(pack_dir: Path, manifest: dict[str, Any], name: str) -> Path:
    """manifest.artifacts 목록에 등록된 산출물만 읽는다."""
    artifacts = manifest.get("artifacts") or []
    if name not in artifacts:
        raise PackIntegrityError(f"manifest.artifacts에 '{name}'이(가) 없습니다.")
    path = pack_dir / name
    if not path.exists():
        raise PackIntegrityError(f"manifest에 등록된 파일이 없습니다: {name}")
    return path


def current_release(manifest: dict[str, Any]) -> dict[str, Any]:
    criteria = manifest.get("criteria") or {}
    cur = criteria.get("current_version")
    for rel in criteria.get("releases") or []:
        if rel.get("version") == cur:
            return rel
    raise PackIntegrityError(f"criteria.current_version={cur!r}에 해당하는 release가 없습니다.")


def read_manifest(pack_dir: str | Path) -> dict[str, Any]:
    path = Path(pack_dir) / "manifest.json"
    if not path.exists():
        raise PackIntegrityError(f"manifest.json이 없습니다: {path}")
    return _read_json(path)


def load_pack(pack_dir: str | Path, verify_hash: bool = True) -> StandardPack:
    """manifest를 읽고 해시를 검증한 뒤 팩 전체를 메모리로 불러온다."""
    root = Path(pack_dir).resolve()
    manifest = read_manifest(root)
    rel = current_release(manifest)
    cur = manifest["criteria"]["current_version"]

    chunks_path = root / rel["chunks"]
    terms_path = root / rel["terms"]
    for path in (chunks_path, terms_path):
        if not path.exists():
            raise PackIntegrityError(f"기준 파일이 없습니다: {path.name}")

    if verify_hash:
        for path, expected, label in (
            (chunks_path, rel.get("chunks_sha256"), "chunks"),
            (terms_path, rel.get("terms_sha256"), "terms"),
        ):
            actual = sha256_file(path)
            if actual != expected:
                raise PackIntegrityError(
                    f"{label} SHA-256 불일치로 적재를 중단합니다: manifest={str(expected)[:12]}… 실제={actual[:12]}…"
                )

    pack = StandardPack(
        pack_dir=root,
        manifest=manifest,
        pack_id=manifest.get("pack_id", root.name),
        criteria_version=cur,
        chunks_sha256=rel.get("chunks_sha256", ""),
        terms_sha256=rel.get("terms_sha256", ""),
        criteria=_read_jsonl(chunks_path),
        terms=_read_jsonl(terms_path),
        rag_chunks=_read_jsonl(_artifact(root, manifest, "rag_chunks.jsonl")),
        evidence=_read_json(_artifact(root, manifest, "evidence_catalog.json")),
        figures=_read_json(_artifact(root, manifest, "figure_review_queue.json")),
    )
    _validate(pack, rel)
    return pack


def _validate(pack: StandardPack, rel: dict[str, Any]) -> None:
    ids = [c.get("criterion_id") for c in pack.criteria]
    if len(ids) != len(set(ids)):
        raise PackIntegrityError("기준 청크 criterion_id 중복이 있습니다.")
    wrong_version = [c["criterion_id"] for c in pack.criteria if c.get("version") != pack.criteria_version]
    if wrong_version:
        raise PackIntegrityError(f"current_version과 다른 기준 청크가 섞여 있습니다: {wrong_version[:3]}")

    counts = rel.get("counts") or {}
    expected = {"criteria": counts.get("chunks"), "terms": counts.get("terms")}
    actual = {"criteria": len(pack.criteria), "terms": len(pack.terms)}
    for key, exp in expected.items():
        if exp is not None and exp != actual[key]:
            raise PackIntegrityError(f"{key} 건수 불일치: manifest={exp} 실제={actual[key]}")

    codes = {e["evd_code"] for e in pack.evidence}
    missing = sorted({code for c in pack.criteria for code in (c.get("evd_codes") or []) if code not in codes})
    if missing:
        raise PackIntegrityError(f"기준 청크가 근거 원장에 없는 코드를 참조합니다: {missing[:5]}")
