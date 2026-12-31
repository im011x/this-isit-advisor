"""인용 근거 원본 PDF 페이지 내 관련 부분 박스/형광펜 표시 (pdf_highlight.py).

방법 A: 기존 벡터 DB와 근거코드(EVD-*)를 변경하지 않고,
PDF 페이지를 이미지로 렌더링할 때 실시간으로 글자 좌표를 찾아 표시한다.
- FAQ(doc_type="faq"): 해당 문항 전체에 빨간 테두리 + 핵심어 노란 표시
- 가이드라인/교육자료: 핵심어가 포함된 줄에 빨간 테두리 + 핵심어 노란 표시 (페이지 65% 초과 시 노란 표시만)
- 그림/미일치 페이지: 오류 없이 원본 페이지를 그대로 반환
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf

_PARTICLE_RE = re.compile(r"(?:에서는|에서의|에서도|으로는|으로의|까지|부터|에서|으로|이나|은|는|이|가|을|를|의|에|로|도|만|과|와|나)$")
_TOKEN_RE = re.compile(r"[A-Za-z0-9가-힣]{2,}")
_FAQ_NUM_RE = re.compile(r"Q0*(\d+)$")

_STOPWORDS: frozenset[str] = frozenset({
    "정보기술", "정보보호", "투자", "투자액", "부문", "비용", "자산", "항목", "금액",
    "인정", "포함", "해당", "분류", "산정", "공시", "경우", "여부", "어떻게", "무엇",
    "어떤", "어느", "관련", "기준", "대상", "가능", "필요", "제출", "자료", "사용",
    "운영", "설치", "구입", "구매", "구입비", "구매비", "설치비", "이용료", "사용료",
    "지급", "발생", "처리", "회사", "기업", "당사", "본사", "일반", "볼수", "있나요",
    "인가요", "되나요", "하나요", "할까요", "있을까요", "인지요", "해당하나요",
    "인정되나요", "포함되나요", "알려주세요", "설명해", "확인해", "비용으로",
    "자산으로", "투자로", "투자에", "정보기술부문", "정보보호부문", "정보기술의",
    "정보보호의", "투자액에", "들어가나요", "보아야", "볼", "수", "및", "등", "또는",
    "그리고", "대한", "위해", "위한", "있음", "없음", "하는", "되는", "되는지", "인지",
    "하는지", "주세요", "알려", "설명", "확인", "비교", "차이", "차이는요", "각각",
    "다르게", "어디", "언제", "왜", "얼마", "얼마나",
})

_RED_STROKE = (0.86, 0.15, 0.15)
_RED_FILL = (0.94, 0.27, 0.27)
_YELLOW_FILL = (1.0, 0.90, 0.20)
_MAX_BOX_AREA_RATIO = 0.65


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", text.lower())


def _clean_token(tok: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9-]+", tok):
        return tok
    stripped = _PARTICLE_RE.sub("", tok)
    return stripped if len(stripped) >= 2 else tok


def extract_keywords(
    question: str,
    terms: list[str] | tuple[str, ...] = (),
    store: Any = None,
    max_keywords: int = 6,
) -> list[str]:
    """핵심어 우선순위: 명시적 용어 → 용어 사전 매칭 → 질문 토큰."""
    prioritized: list[str] = []
    fallback: list[str] = []

    for t in terms:
        clean = " ".join(str(t).split())
        if len(clean) >= 2:
            prioritized.append(clean)

    if store is not None and question:
        try:
            for hit in store.lookup_terms(question) or []:
                term = " ".join(str(hit.get("term", "")).split())
                if len(term) >= 2 and term not in _STOPWORDS:
                    prioritized.append(term)
        except Exception:
            pass

    if question:
        for raw in _TOKEN_RE.findall(question):
            tok = _clean_token(raw)
            if len(tok) < 2 or tok.lower() in _STOPWORDS or tok in _STOPWORDS:
                continue
            if re.fullmatch(r"\d+", tok):
                continue
            fallback.append(tok)

    seen: set[str] = set()
    result: list[str] = []
    for bucket in (sorted(prioritized, key=len, reverse=True), sorted(fallback, key=len, reverse=True)):
        for kw in bucket:
            key = kw.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(kw)
            if len(result) >= max_keywords:
                return result
    return result


def _page_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for ln in block.get("lines", []):
            spans = ln.get("spans", [])
            text = "".join(sp.get("text", "") for sp in spans).strip()
            if not text:
                continue
            max_size = max((float(sp.get("size", 0.0)) for sp in spans), default=0.0)
            lines.append({"rect": pymupdf.Rect(ln["bbox"]), "text": text, "max_size": max_size})
    return lines


def _union_rects(rects: list[pymupdf.Rect]) -> pymupdf.Rect:
    box = pymupdf.Rect(rects[0])
    for r in rects[1:]:
        box |= r
    return box


def _pad_and_clamp(rect: pymupdf.Rect, page_rect: pymupdf.Rect, dx: float = 8.0, dy: float = 6.0) -> pymupdf.Rect:
    return pymupdf.Rect(
        max(page_rect.x0 + 2, rect.x0 - dx),
        max(page_rect.y0 + 2, rect.y0 - dy),
        min(page_rect.x1 - 2, rect.x1 + dx),
        min(page_rect.y1 - 2, rect.y1 + dy),
    )


def find_faq_box(page: pymupdf.Page, evd_code: str, chunk_text: str = "") -> pymupdf.Rect | None:
    """FAQ 페이지에서 해당 문항 번호(marker)부터 다음 문항 직전까지의 영역을 반환한다."""
    lines = _page_lines(page)
    if not lines:
        return None
    page_rect = page.rect
    match = _FAQ_NUM_RE.search(evd_code or "")
    q_num = int(match.group(1)) if match else None

    if q_num is not None:
        markers = [
            ln for ln in lines
            if ln["rect"].x0 < 110 and ln["rect"].y0 > 60 and re.fullmatch(r"\d{1,3}", ln["text"])
        ]
        target = next((m for m in markers if int(m["text"]) == q_num), None)
        if target is not None:
            y_start = target["rect"].y0
            y_end = page_rect.height - 45
            for other in markers:
                if other["rect"].y0 > y_start + 10:
                    y_end = min(y_end, other["rect"].y0 - 6)
            for ln in lines:
                if ln["rect"].y0 <= y_start + 10:
                    continue
                if ln["max_size"] >= 16:
                    y_end = min(y_end, ln["rect"].y0 - 6)
                elif "임의 복제" in ln["text"] or "발행일" in ln["text"]:
                    y_end = min(y_end, ln["rect"].y0 - 4)

            item_rects = [
                ln["rect"] for ln in lines
                if y_start - 4 <= ln["rect"].y0 < y_end and ln["rect"].y1 >= 60
            ]
            if item_rects:
                box = _union_rects(item_rects)
                box.x0 = max(4.0, min(box.x0, target["rect"].x0 - 12.0))
                return _pad_and_clamp(box, page_rect, dx=8.0, dy=6.0)

    # 마커를 못 찾은 경우: 청크 문장 조각으로 줄 매칭 폴백
    chunk_norms = [_norm(s) for s in chunk_text.splitlines() if len(_norm(s)) >= 8]
    if not chunk_norms:
        return None
    hits = [
        ln["rect"] for ln in lines
        if ln["rect"].y1 >= 60
        and len(_norm(ln["text"])) >= 6
        and any(_norm(ln["text"]) in cn or cn[:16] in _norm(ln["text"]) for cn in chunk_norms)
    ]
    if not hits:
        return None
    return _pad_and_clamp(_union_rects(hits), page_rect, dx=8.0, dy=6.0)


def _dedupe_rects(rects: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    kept: list[pymupdf.Rect] = []
    for r in rects:
        if any((r & k).get_area() > 0.7 * min(r.get_area(), k.get_area()) for k in kept if k.get_area() > 0 and r.get_area() > 0):
            continue
        kept.append(r)
    return kept


def _merge_line_boxes(rects: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    if not rects:
        return []
    boxes = [pymupdf.Rect(r) for r in sorted(rects, key=lambda r: (r.y0, r.x0))]
    merged = True
    while merged:
        merged = False
        next_boxes: list[pymupdf.Rect] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                cand = boxes[j]
                x_overlap = min(cur.x1, cand.x1) - max(cur.x0, cand.x0)
                v_gap = max(cand.y0 - cur.y1, cur.y0 - cand.y1)
                if x_overlap > 10 and v_gap <= 14:
                    cur |= cand
                    used[j] = True
                    merged = True
            next_boxes.append(cur)
        boxes = next_boxes
    return boxes


def find_keyword_highlights(
    page: pymupdf.Page,
    keywords: list[str],
    clip: pymupdf.Rect | None = None,
) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """키워드 하이라이트 영역과 (clip이 없을 때) 병합된 줄 테두리 박스를 반환한다."""
    page_rect = page.rect
    kw_rects: list[pymupdf.Rect] = []
    for kw in keywords:
        if len(kw) < 2:
            continue
        for r in page.search_for(kw, clip=clip):
            rect = pymupdf.Rect(r)
            if clip is None and (rect.y1 < 55 or rect.y0 > page_rect.height - 45):
                continue
            kw_rects.append(rect)

    kw_rects = _dedupe_rects(kw_rects)
    if clip is not None or not kw_rects:
        return kw_rects, []

    lines = _page_lines(page)
    matched_lines: list[pymupdf.Rect] = []
    for ln in lines:
        lr = ln["rect"]
        if lr.y1 < 55 or lr.y0 > page_rect.height - 45:
            continue
        if any(lr.intersects(kr) for kr in kw_rects):
            matched_lines.append(_pad_and_clamp(lr, page_rect, dx=5.0, dy=3.0))

    line_boxes = _merge_line_boxes(_dedupe_rects(matched_lines))
    page_area = page_rect.get_area() or 1.0
    total_area = sum(b.get_area() for b in line_boxes)
    if total_area > _MAX_BOX_AREA_RATIO * page_area:
        return kw_rects, []
    return kw_rects, line_boxes


def render_highlighted_page(
    pdf_path: Path,
    page_number: int,
    item: dict[str, Any],
    chunk_text: str = "",
    question: str = "",
    terms: list[str] | tuple[str, ...] = (),
    store: Any = None,
    highlight: bool = True,
    dpi: int = 144,
) -> tuple[bytes, dict[str, Any]]:
    """원본 PDF 페이지를 PNG로 렌더링하고, 가능하면 관련 부분을 박스와 노란 표시로 강조한다."""
    meta: dict[str, Any] = {"mode": "none", "boxes": 0, "keywords": 0}
    with pymupdf.open(pdf_path) as pdf:
        if not 1 <= page_number <= pdf.page_count:
            raise IndexError(f"Page out of range: {page_number}")
        page = pdf[page_number - 1]

        if highlight and item.get("doc_type") == "faq":
            faq_box = find_faq_box(page, str(item.get("evd_code", "")), chunk_text=chunk_text)
            if faq_box is not None:
                kw_source = question
                if not kw_source and not terms and chunk_text:
                    kw_source = re.split(r"(?:^|\s)A\.\s", chunk_text, maxsplit=1)[0]
                    kw_source = re.sub(r"^\s*Q\d+\.\s*", "", kw_source)
                keywords = extract_keywords(kw_source, terms=terms, store=store)
                kw_rects, _ = find_keyword_highlights(page, keywords, clip=faq_box)
                for kr in kw_rects:
                    page.draw_rect(kr, color=None, fill=_YELLOW_FILL, fill_opacity=0.38, width=0)
                page.draw_rect(faq_box, color=_RED_STROKE, fill=_RED_FILL, fill_opacity=0.05, width=2.0)
                meta = {"mode": "faq", "boxes": 1, "keywords": len(kw_rects)}
        elif highlight and item.get("doc_type") != "figure":
            keywords = extract_keywords(question, terms=terms, store=store)
            kw_rects, line_boxes = find_keyword_highlights(page, keywords, clip=None)
            for kr in kw_rects:
                page.draw_rect(kr, color=None, fill=_YELLOW_FILL, fill_opacity=0.38, width=0)
            for lb in line_boxes:
                page.draw_rect(lb, color=_RED_STROKE, fill=_RED_FILL, fill_opacity=0.05, width=1.8)
            if kw_rects or line_boxes:
                meta = {"mode": "keyword", "boxes": len(line_boxes), "keywords": len(kw_rects)}

        png_bytes = page.get_pixmap(dpi=dpi, alpha=False).tobytes("png")
    return png_bytes, meta
