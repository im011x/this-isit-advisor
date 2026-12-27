"""S-05 그림 HITL 보조 함수 (figure_indexer.py).

- render_page_png      : PyMuPDF(fitz)로 PDF 페이지를 사람이 읽을 수 있는 PNG로 렌더링 (선택 의존성)
- render_queue_thumbnails: 그림 검토 큐의 페이지 썸네일을 인덱스 폴더(figures/)에 생성
- figure_chunk_text    : 사람이 승인한 캡션·구조·키워드를 검색용 청크 본문으로 변환
팩 폴더에는 아무것도 쓰지 않는다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def fitz_available() -> bool:
    try:
        import fitz  # noqa: F401

        return True
    except Exception:
        return False


def render_page_png(pdf_path: str | Path, page_no: int, out_path: str | Path, zoom: float = 1.5) -> bool:
    """1부터 시작하는 page_no 페이지를 PNG로 저장한다. fitz가 없거나 실패하면 False."""
    try:
        import fitz
    except Exception:
        return False
    try:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with fitz.open(str(pdf_path)) as doc:
            page = doc.load_page(page_no - 1)
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            pix.save(str(out))
        return True
    except Exception:
        return False


def thumbnail_rel_path(doc_id: str, page: int) -> str:
    return f"figures/{doc_id}_p{int(page):03d}.png"


def render_queue_thumbnails(
    figures: list[dict[str, Any]], documents: list[dict[str, Any]], pdf_dir: str | Path, out_dir: str | Path
) -> dict[str, str]:
    """그림 큐 항목별 썸네일을 렌더링하고 {evd_code: 상대경로}를 반환한다."""
    files = {d.get("doc_id"): d.get("file_name") for d in documents}
    result: dict[str, str] = {}
    for fig in figures:
        file_name = files.get(fig.get("doc_id"))
        if not file_name or not fig.get("page"):
            continue
        pdf_path = Path(pdf_dir) / file_name
        if not pdf_path.exists():
            continue
        rel = thumbnail_rel_path(fig["doc_id"], fig["page"])
        target = Path(out_dir) / rel
        if target.exists() or render_page_png(pdf_path, int(fig["page"]), target):
            result[fig["evd_code"]] = rel
    return result


def figure_chunk_text(evd_code: str, page: Any, caption: str, structure_summary: str, keywords: list[str]) -> str:
    parts = [f"[사람 검증 그림 {evd_code} p.{page}] {caption.strip()}"]
    if structure_summary.strip():
        parts.append(f"구조: {structure_summary.strip()}")
    if keywords:
        parts.append("키워드: " + ", ".join(keywords))
    return "\n".join(parts)
