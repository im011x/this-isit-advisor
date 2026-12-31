"""대화 기록 Word(.docx) 및 텍스트 내보내기 모듈 (chat_export.py)

표준 라이브러리만 사용해 OOXML(.docx) 문서를 생성한다.
- 프론트엔드 컨테이너에 python-docx/pymupdf를 추가 설치하지 않고도 동작한다.
- 판별 과정 그림(SVG)은 외부에서 전달받은 svg_to_png 콜백(또는 로컬 pymupdf)으로
  고해상도 PNG로 변환해 문서 안에 직접 삽입한다.
- 추후 '메일 보내기' 기능의 첨부파일(.docx) 및 본문(plain text) 생성에 그대로 재사용한다.
"""

from __future__ import annotations

from datetime import datetime
import io
import re
import struct
from typing import Any, Callable
from urllib.parse import quote
from xml.sax.saxutils import escape as _xml_escape
import zipfile

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_INLINE_RE = re.compile(r"(\*\*[^*\n]+\*\*|`[^`\n]+`)")

_FILTER_LABELS = {
    "auto": "질문에 맞게 자동 선택",
    "with_criteria": "공식 문서 + 자체 기준",
    "official_only": "공식 문서만",
    "with_reference": "교육자료까지 포함",
}

_INTENT_LABELS = {
    "I": "항목 판별",
    "S": "제도 안내",
    "M": "산정",
    "D": "개념",
    "V": "자료 검증",
    "X": "담당자",
    "C": "계산",
    "L": "장부",
    "W": "날씨",
    "F": "환율",
    "P": "응답 방식",
    "U": "사용법",
    "G": "인사",
    "O": "범위 외",
}

_STATUS_LABELS = {
    "waiting": "선택 대기",
    "needs_input": "정보 필요",
    "blocked": "차단",
    "simulated": "모의 응답",
    "needs_file": "자료 필요",
    "unavailable": "정보 없음",
    "unverified": "근거 부족",
    "done": "처리 완료",
}

_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

_ROOT_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Malgun Gothic" w:hAnsi="Malgun Gothic" w:eastAsia="Malgun Gothic" w:cs="Malgun Gothic"/>
        <w:color w:val="1E293B"/>
        <w:sz w:val="20"/>
        <w:szCs w:val="20"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="60" w:line="276" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:qFormat/>
  </w:style>
</w:styles>"""


def _clean_text(text: Any) -> str:
    return _CONTROL_RE.sub("", str(text if text is not None else ""))


def _x(text: Any) -> str:
    return _xml_escape(_clean_text(text), {'"': "&quot;"})


def make_export_filename(exported_at: datetime | None = None) -> str:
    dt = exported_at or datetime.now()
    return f"ThisISIT_chat_{dt.strftime('%Y%m%d_%H%M')}.docx"


def make_mail_subject(exported_at: datetime | None = None) -> str:
    dt = exported_at or datetime.now()
    return f"[This ISIT Advisor] 정보보호 공시 상담 대화 기록 ({dt.strftime('%Y-%m-%d %H:%M')})"


def build_mailto_url(
    to_email: str,
    subject: str,
    body: str,
    *,
    max_body_chars: int = 1600,
) -> str:
    """로컬 메일 앱 호출용 mailto: URL을 만든다 (공백은 %20 인코딩)."""
    clean_to = re.sub(r"[\r\n]+", "", str(to_email or "")).strip()
    clean_subject = re.sub(r"[\r\n]+", " ", str(subject or "")).strip()
    clean_body = str(body or "")
    if len(clean_body) > max_body_chars:
        clean_body = (
            clean_body[:max_body_chars].rstrip()
            + "\n\n... (전체 내용과 판별 과정 그림은 Word 문서로 저장해 확인해 주세요)"
        )
    params = f"subject={quote(clean_subject, safe='')}&body={quote(clean_body, safe='')}"
    return f"mailto:{quote(clean_to, safe='@.,;+-_')}?{params}"


def format_elapsed(seconds: Any) -> str:
    if seconds is None:
        return ""
    try:
        sec = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return ""
    if sec >= 60:
        mins = int(sec // 60)
        rem = sec - mins * 60
        return f"{mins}분 {rem:.1f}초"
    if sec >= 10:
        return f"{sec:.1f}초"
    return f"{sec:.2f}초"


def _turn_status_label(assistant_data: dict[str, Any] | None) -> str:
    if assistant_data is None:
        return "응답 없음"
    elapsed = format_elapsed(assistant_data.get("seconds"))
    if "answer" not in assistant_data:
        return f"오류 · {elapsed}" if elapsed else "오류"
    if assistant_data.get("pending"):
        return f"확인 대기 · {elapsed}" if elapsed else "확인 대기"
    return f"응답 {elapsed}" if elapsed else "완료"


def _default_svg_to_png(svg: str) -> bytes | None:
    """로컬 환경에 pymupdf가 있으면 SVG를 PNG(1.5배율)로 변환한다."""
    svg_text = (svg or "").strip()
    if not svg_text.startswith("<svg"):
        return None
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[no-redef]
        except ImportError:
            return None
    try:
        doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
        try:
            pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5))
            return pix.tobytes("png")
        finally:
            doc.close()
    except Exception:
        return None


def _png_dimensions(png_bytes: bytes | None) -> tuple[int, int] | None:
    if not png_bytes or len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width, height = struct.unpack(">II", png_bytes[16:24])
    if width <= 0 or height <= 0:
        return None
    return width, height


def _run_xml(
    text: str,
    *,
    bold: bool = False,
    color: str | None = None,
    size_half_pt: int | None = None,
    code: bool = False,
) -> str:
    rpr_parts: list[str] = []
    if code:
        rpr_parts.append(
            '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="Malgun Gothic" w:cs="Consolas"/>'
        )
        rpr_parts.append('<w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/>')
    if bold:
        rpr_parts.append("<w:b/><w:bCs/>")
    if color:
        rpr_parts.append(f'<w:color w:val="{color}"/>')
    if size_half_pt:
        rpr_parts.append(f'<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>')
    rpr = f"<w:rPr>{''.join(rpr_parts)}</w:rPr>" if rpr_parts else ""
    escaped = _x(text)
    space_attr = ' xml:space="preserve"' if (escaped.startswith(" ") or escaped.endswith(" ") or "  " in escaped) else ""
    return f"<w:r>{rpr}<w:t{space_attr}>{escaped}</w:t></w:r>"


def _inline_runs_xml(
    text: str,
    *,
    default_bold: bool = False,
    default_color: str | None = None,
    size_half_pt: int | None = None,
) -> str:
    parts: list[str] = []
    pos = 0
    cleaned = _clean_text(text)
    for match in _INLINE_RE.finditer(cleaned):
        if match.start() > pos:
            parts.append(
                _run_xml(
                    cleaned[pos:match.start()],
                    bold=default_bold,
                    color=default_color,
                    size_half_pt=size_half_pt,
                )
            )
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            parts.append(
                _run_xml(
                    token[2:-2],
                    bold=True,
                    color=default_color,
                    size_half_pt=size_half_pt,
                )
            )
        elif token.startswith("`") and token.endswith("`"):
            parts.append(
                _run_xml(
                    token[1:-1],
                    bold=default_bold,
                    color="0F172A",
                    size_half_pt=size_half_pt,
                    code=True,
                )
            )
        pos = match.end()
    if pos < len(cleaned):
        parts.append(
            _run_xml(
                cleaned[pos:],
                bold=default_bold,
                color=default_color,
                size_half_pt=size_half_pt,
            )
        )
    if not parts:
        parts.append(_run_xml("", bold=default_bold, color=default_color, size_half_pt=size_half_pt))
    return "".join(parts)


def _para_xml(
    runs_xml: str,
    *,
    before: int = 0,
    after: int = 60,
    left_indent: int = 0,
    fill: str | None = None,
    border_left: tuple[str, int, int] | None = None,
    border_bottom: tuple[str, int, int] | None = None,
    keep_next: bool = False,
    align: str | None = None,
) -> str:
    ppr_parts = [f'<w:spacing w:before="{before}" w:after="{after}" w:line="276" w:lineRule="auto"/>']
    if left_indent:
        ppr_parts.append(f'<w:ind w:left="{left_indent}"/>')
    if align:
        ppr_parts.append(f'<w:jc w:val="{align}"/>')
    if border_left or border_bottom:
        pbdr_parts = []
        if border_left:
            color, sz, space = border_left
            pbdr_parts.append(f'<w:left w:val="single" w:sz="{sz}" w:space="{space}" w:color="{color}"/>')
        if border_bottom:
            color, sz, space = border_bottom
            pbdr_parts.append(f'<w:bottom w:val="single" w:sz="{sz}" w:space="{space}" w:color="{color}"/>')
        ppr_parts.append(f"<w:pBdr>{''.join(pbdr_parts)}</w:pBdr>")
    if fill:
        ppr_parts.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>')
    if keep_next:
        ppr_parts.append("<w:keepNext/>")
    return f"<w:p><w:pPr>{''.join(ppr_parts)}</w:pPr>{runs_xml}</w:p>"


def _image_para_xml(rel_id: str, img_id: int, px_w: int, px_h: int, alt: str) -> str:
    # A4 usable width ~168mm (6,048,000 EMU), max height ~130mm (4,680,000 EMU)
    max_cx = 6_048_000
    max_cy = 4_680_000
    scale = min(max_cx / px_w, max_cy / px_h)
    cx = max(1, int(px_w * scale))
    cy = max(1, int(px_h * scale))
    doc_pr_id = img_id * 2 - 1
    pic_id = img_id * 2
    alt_esc = _x(alt)
    drawing = (
        f'<w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{doc_pr_id}" name="Diagram {img_id}" descr="{alt_esc}"/>'
        f'<wp:cNvGraphicFramePr>'
        f'<a:graphicFrameLocks noChangeAspect="1"/>'
        f'</wp:cNvGraphicFramePr>'
        f'<a:graphic>'
        f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic>'
        f'<pic:nvPicPr>'
        f'<pic:cNvPr id="{pic_id}" name="diagram_{img_id}.png" descr="{alt_esc}"/>'
        f'<pic:cNvPicPr/>'
        f'</pic:nvPicPr>'
        f'<pic:blipFill>'
        f'<a:blip r:embed="{rel_id}"/>'
        f'<a:stretch><a:fillRect/></a:stretch>'
        f'</pic:blipFill>'
        f'<pic:spPr>'
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f'</pic:spPr>'
        f'</pic:pic>'
        f'</a:graphicData>'
        f'</a:graphic>'
        f'</wp:inline>'
        f'</w:drawing></w:r>'
    )
    return _para_xml(drawing, before=30, after=80, align="center")


def _meta_table_xml(rows: list[tuple[str, str]]) -> str:
    # A4 portrait (11906 dxa) - 20mm margins (1134 * 2) = 9638 dxa usable width
    col_widths = (2400, 7238)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
    tr_xmls: list[str] = []
    for label, value in rows:
        label_cell = (
            f'<w:tc><w:tcPr><w:tcW w:w="{col_widths[0]}" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/>'
            f'<w:tcMar><w:top w:w="70" w:type="dxa"/><w:left w:w="120" w:type="dxa"/>'
            f'<w:bottom w:w="70" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>'
            f"</w:tcPr>"
            + _para_xml(_run_xml(label, bold=True, color="334155", size_half_pt=18), after=0)
            + "</w:tc>"
        )
        value_cell = (
            f'<w:tc><w:tcPr><w:tcW w:w="{col_widths[1]}" w:type="dxa"/>'
            f'<w:tcMar><w:top w:w="70" w:type="dxa"/><w:left w:w="120" w:type="dxa"/>'
            f'<w:bottom w:w="70" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>'
            f"</w:tcPr>"
            + _para_xml(_run_xml(value, color="1E293B", size_half_pt=18), after=0)
            + "</w:tc>"
        )
        tr_xmls.append(f"<w:tr>{label_cell}{value_cell}</w:tr>")
    return (
        "<w:tbl>"
        "<w:tblPr>"
        '<w:tblW w:w="9638" w:type="dxa"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        "</w:tblBorders>"
        "</w:tblPr>"
        f"<w:tblGrid>{grid}</w:tblGrid>"
        f"{''.join(tr_xmls)}"
        "</w:tbl>"
    )


def _data_table_xml(headers: list[str], rows: list[list[str]], col_widths: list[int]) -> str:
    total_w = sum(col_widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
    hdr_cells = []
    for h, w in zip(headers, col_widths):
        hdr_cells.append(
            f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="E2E8F0"/>'
            f'<w:tcMar><w:top w:w="50" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
            f'<w:bottom w:w="50" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar>'
            f"</w:tcPr>"
            + _para_xml(_run_xml(h, bold=True, color="1E293B", size_half_pt=17), after=0)
            + "</w:tc>"
        )
    tr_xmls = [f"<w:tr><w:trPr><w:tblHeader/></w:trPr>{''.join(hdr_cells)}</w:tr>"]
    for row in rows:
        cells = []
        for val, w in zip(row, col_widths):
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>'
                f'<w:tcMar><w:top w:w="45" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
                f'<w:bottom w:w="45" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar>'
                f"</w:tcPr>"
                + _para_xml(_run_xml(_clean_text(val), color="1E293B", size_half_pt=17), after=0)
                + "</w:tc>"
            )
        tr_xmls.append(f"<w:tr>{''.join(cells)}</w:tr>")
    return (
        "<w:tbl>"
        "<w:tblPr>"
        f'<w:tblW w:w="{total_w}" w:type="dxa"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        "</w:tblBorders>"
        "</w:tblPr>"
        f"<w:tblGrid>{grid}</w:tblGrid>"
        f"{''.join(tr_xmls)}"
        "</w:tbl>"
    )


def _markdown_paragraphs_xml(text: str) -> list[str]:
    paragraphs: list[str] = []
    for raw_line in _clean_text(text).splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("# ", "## ", "### ", "#### ")):
            heading_text = stripped.lstrip("#").strip()
            paragraphs.append(
                _para_xml(
                    _inline_runs_xml(heading_text, default_bold=True, default_color="0F766E", size_half_pt=21),
                    before=100,
                    after=40,
                    keep_next=True,
                )
            )
        elif stripped.startswith("> "):
            paragraphs.append(
                _para_xml(
                    _inline_runs_xml(stripped[2:].strip(), default_color="334155", size_half_pt=19),
                    before=30,
                    after=40,
                    left_indent=240,
                    fill="F8FAFC",
                    border_left=("15968C", 18, 8),
                )
            )
        elif stripped.startswith(("- ", "* ")):
            paragraphs.append(
                _para_xml(
                    _run_xml("• ", bold=True, color="0F766E", size_half_pt=19)
                    + _inline_runs_xml(stripped[2:].strip(), size_half_pt=19),
                    after=35,
                    left_indent=260,
                )
            )
        elif re.match(r"^\d+\.\s+", stripped):
            paragraphs.append(
                _para_xml(
                    _inline_runs_xml(stripped, size_half_pt=19),
                    after=35,
                    left_indent=260,
                )
            )
        else:
            paragraphs.append(_para_xml(_inline_runs_xml(stripped, size_half_pt=20), after=50))
    return paragraphs


def _step_details_xml(nodes: list[str], steps: list[str], details: dict[str, Any]) -> list[str]:
    blocks: list[str] = []
    if not details or not nodes or not steps:
        return blocks
    any_rendered = False
    for step_num, (node_id, step_label) in enumerate(zip(nodes, steps), start=1):
        info = details.get(node_id)
        if not info:
            continue
        if not any_rendered:
            blocks.append(
                _para_xml(
                    _run_xml("단계별 사용 데이터 상세", bold=True, color="334155", size_half_pt=19),
                    before=80,
                    after=35,
                    keep_next=True,
                )
            )
            any_rendered = True
        summary = _clean_text(info.get("summary", ""))
        title_runs = _run_xml(f"{step_num}. {step_label}", bold=True, color="0F766E", size_half_pt=18)
        if summary:
            title_runs += _run_xml(f" — {summary}", color="1E293B", size_half_pt=18)
        blocks.append(_para_xml(title_runs, before=55, after=25, keep_next=True))

        for cand in info.get("candidates") or []:
            blocks.append(
                _para_xml(
                    _run_xml("• ", bold=True, color="64748B", size_half_pt=17)
                    + _run_xml(_clean_text(cand), color="334155", size_half_pt=17),
                    after=20,
                    left_indent=260,
                )
            )

        docs = info.get("docs") or []
        if docs:
            rows = [
                [
                    str(d.get("code", "")),
                    str(d.get("score", 0)),
                    ", ".join(str(ch) for ch in (d.get("channels") or [])),
                    " / ".join(str(q)[:40] for q in (d.get("matched_queries") or [])),
                    str(d.get("snippet", "")),
                ]
                for d in docs
            ]
            blocks.append(_data_table_xml(["근거코드", "점수", "채널", "출처 쿼리", "요약"], rows, [1650, 750, 1100, 2100, 4038]))
            blocks.append(_para_xml(_run_xml(""), after=25))

        selected = info.get("selected") or []
        if selected:
            blocks.append(
                _para_xml(
                    _run_xml("선택 · 유지 항목", bold=True, color="475569", size_half_pt=17),
                    before=25,
                    after=20,
                    left_indent=180,
                    keep_next=True,
                )
            )
            if isinstance(selected[0], dict):
                rows = [
                    [
                        str(d.get("code", "")),
                        (
                            f"{d.get('score', 0)} → {d['rerank_score']}"
                            if d.get("rerank_score") is not None
                            else str(d.get("score", 0))
                        ),
                        ", ".join(str(ch) for ch in (d.get("channels") or [])),
                        str(d.get("snippet", "")),
                    ]
                    for d in selected
                ]
                blocks.append(_data_table_xml(["근거코드", "점수", "채널", "요약"], rows, [1750, 1200, 1250, 5438]))
                blocks.append(_para_xml(_run_xml(""), after=25))
            else:
                for item in selected:
                    blocks.append(
                        _para_xml(
                            _run_xml("• ", bold=True, color="0F766E", size_half_pt=17)
                            + _run_xml(_clean_text(item), color="334155", size_half_pt=17),
                            after=18,
                            left_indent=260,
                        )
                    )

        dropped = info.get("dropped") or []
        if dropped:
            blocks.append(
                _para_xml(
                    _run_xml("탈락 · 제외 항목", bold=True, color="991B1B", size_half_pt=17),
                    before=25,
                    after=20,
                    left_indent=180,
                    keep_next=True,
                )
            )
            if isinstance(dropped[0], dict):
                rows = [
                    [
                        str(d.get("code", "")),
                        str(d.get("score", 0)),
                        str(d.get("reason", "")),
                    ]
                    for d in dropped
                ]
                blocks.append(_data_table_xml(["근거코드", "점수", "탈락 사유"], rows, [2000, 1000, 6638]))
                blocks.append(_para_xml(_run_xml(""), after=25))
            else:
                for item in dropped:
                    blocks.append(
                        _para_xml(
                            _run_xml("• ", bold=True, color="991B1B", size_half_pt=17)
                            + _run_xml(_clean_text(item), color="7F1D1D", size_half_pt=17),
                            after=18,
                            left_indent=260,
                        )
                    )

        excerpt = info.get("excerpt")
        if excerpt:
            blocks.append(
                _para_xml(
                    _run_xml(_clean_text(excerpt), color="475569", size_half_pt=17),
                    before=15,
                    after=25,
                    left_indent=220,
                    fill="F8FAFC",
                    border_left=("CBD5E1", 12, 8),
                )
            )

        metrics = info.get("metrics") or {}
        if metrics:
            parts = []
            for k, v in metrics.items():
                try:
                    parts.append(f"{k}={float(v):.3f}s")
                except (TypeError, ValueError):
                    parts.append(f"{k}={v}")
            blocks.append(
                _para_xml(
                    _run_xml("단계별 소요 시간: " + " · ".join(parts), color="64748B", size_half_pt=16),
                    before=0,
                    after=25,
                    left_indent=180,
                )
            )
    return blocks


def build_chat_plain_text(
    history: list[dict[str, Any]],
    *,
    username: str = "",
    role: str = "",
    exported_at: datetime | None = None,
) -> str:
    """대화 기록을 일반 텍스트로 정리한다 (추후 메일 본문 등에 재사용)."""
    dt = exported_at or datetime.now()
    turn_count = (len(history) + 1) // 2
    account = f"{username} ({role})" if username and role else (username or "-")
    lines = [
        "This ISIT Advisor 상담 대화 기록",
        f"저장 일시: {dt.strftime('%Y-%m-%d %H:%M:%S')}",
        f"로그인 계정: {account}",
        f"총 문의 건수: {turn_count}건",
        "",
    ]
    if not history:
        lines.append("저장된 대화 내용이 없습니다.")
        return "\n".join(lines)

    for start in range(0, len(history), 2):
        turn_no = start // 2 + 1
        turn_msgs = history[start:start + 2]
        user_msg = next((m for m in turn_msgs if m.get("role") == "user"), None)
        asst_msg = next((m for m in turn_msgs if m.get("role") == "assistant"), None)
        data = (asst_msg or {}).get("data")
        header = f"[문의 #{turn_no}] {_turn_status_label(data)}"
        if isinstance(data, dict) and data.get("judgment"):
            conf = data.get("confidence")
            if conf is not None:
                header += f" | 판정: {data['judgment']} (신뢰도 {int(float(conf) * 100)}%)"
            else:
                header += f" | 판정: {data['judgment']}"
        lines.append("=" * 50)
        lines.append(header)
        lines.append(f"질문: {_clean_text((user_msg or {}).get('text', ''))}")
        if isinstance(data, dict) and "answer" in data:
            lines.append("답변:")
            lines.append(_clean_text(data["answer"]))
            codes = data.get("evidence_codes") or []
            if codes:
                lines.append("인용 근거: " + ", ".join(str(c) for c in codes))
            views = ((data.get("trace") or {}).get("diagrams") or {}).get("views") or []
            for v_idx, view in enumerate(views, start=1):
                steps = view.get("steps") or []
                if steps:
                    prefix = f"실행 순서(작업 {v_idx}): " if len(views) > 1 else "실행 순서: "
                    lines.append(prefix + " → ".join(str(s) for s in steps))
        elif isinstance(data, dict):
            lines.append("오류: " + _clean_text(data.get("error", "알 수 없는 오류")))
        lines.append("")
    return "\n".join(lines).rstrip()


def build_chat_docx(
    history: list[dict[str, Any]],
    *,
    username: str = "",
    role: str = "",
    filter_preset: str = "",
    response_mode: str = "",
    health: dict[str, Any] | None = None,
    exported_at: datetime | None = None,
    svg_to_png: Callable[[str], bytes | None] | None = None,
) -> bytes:
    """현재 대화 기록(판별 과정 그림·실행 순서 상세 데이터 포함)을 편집 가능한 Word(.docx)로 생성한다."""
    dt = exported_at or datetime.now()
    converter = svg_to_png if svg_to_png is not None else _default_svg_to_png
    media_items: list[tuple[str, str, bytes]] = []  # (rel_id, archive_path, png_bytes)

    def _embed_svg(svg: str, alt: str) -> str:
        try:
            png = converter(svg)
        except Exception:
            png = None
        dims = _png_dimensions(png)
        if not png or not dims:
            return _para_xml(
                _run_xml("(그림을 이미지로 변환하지 못했습니다)", color="64748B", size_half_pt=17),
                after=40,
                left_indent=180,
            )
        img_id = len(media_items) + 1
        rel_id = f"rIdImg{img_id}"
        archive_path = f"word/media/diagram_{img_id}.png"
        media_items.append((rel_id, archive_path, png))
        return _image_para_xml(rel_id, img_id, dims[0], dims[1], alt)

    turn_count = (len(history) + 1) // 2
    account = f"{username} ({role})" if username and role else (username or "-")
    filter_label = _FILTER_LABELS.get(filter_preset, filter_preset or "-")
    settings_label = f"검색 범위: {filter_label}"
    if response_mode:
        settings_label += f" / 응답 방식: {response_mode}"

    bundle_ver = (health or {}).get("bundle_version") or ""
    model_name = (health or {}).get("model") or ""
    for msg in reversed(history):
        if msg.get("role") == "assistant" and isinstance(msg.get("data"), dict):
            trace = msg["data"].get("trace") or {}
            bundle_ver = bundle_ver or trace.get("bundle_version") or ""
            model_name = model_name or trace.get("model") or ""
            if bundle_ver and model_name:
                break
    bundle_label = " · ".join(x for x in (bundle_ver, model_name) if x) or "-"

    body: list[str] = [
        _para_xml(
            _run_xml("This ISIT Advisor 상담 대화 기록", bold=True, color="0F766E", size_half_pt=32),
            before=0,
            after=40,
            keep_next=True,
        ),
        _para_xml(
            _run_xml("정보보호 공시 IT·IS 투자액 판별 · 근거 검증 상담 내용", color="64748B", size_half_pt=20),
            before=0,
            after=140,
            border_bottom=("15968C", 12, 6),
        ),
        _meta_table_xml(
            [
                ("저장 일시", dt.strftime("%Y-%m-%d %H:%M:%S")),
                ("로그인 계정", account),
                ("총 문의 건수", f"{turn_count}건"),
                ("대화 설정", settings_label),
                ("지식 번들 · 모델", bundle_label),
            ]
        ),
        _para_xml(_run_xml(""), before=0, after=80),
    ]

    if not history:
        body.append(
            _para_xml(
                _run_xml("저장된 대화 내용이 없습니다.", color="64748B", size_half_pt=20),
                before=80,
                after=80,
                fill="F8FAFC",
                border_left=("CBD5E1", 12, 8),
            )
        )
    else:
        for start in range(0, len(history), 2):
            turn_no = start // 2 + 1
            is_odd = turn_no % 2 == 1
            hdr_fill = "E6F4F1" if is_odd else "EEF2F6"
            accent = "0F766E" if is_odd else "64748B"

            turn_msgs = history[start:start + 2]
            user_msg = next((m for m in turn_msgs if m.get("role") == "user"), None)
            asst_msg = next((m for m in turn_msgs if m.get("role") == "assistant"), None)
            data = (asst_msg or {}).get("data") if isinstance((asst_msg or {}).get("data"), dict) else None

            hdr_parts = [f"문의 #{turn_no}", _turn_status_label(data)]
            if data and data.get("judgment"):
                conf = data.get("confidence")
                if conf is not None:
                    hdr_parts.append(f"판정: {data['judgment']} (신뢰도 {int(float(conf) * 100)}%)")
                else:
                    hdr_parts.append(f"판정: {data['judgment']}")
            body.append(
                _para_xml(
                    _run_xml("  |  ".join(hdr_parts), bold=True, color=accent, size_half_pt=21),
                    before=160,
                    after=70,
                    fill=hdr_fill,
                    border_left=(accent, 24, 10),
                    keep_next=True,
                )
            )

            # 질문 영역
            q_text = _clean_text((user_msg or {}).get("text", ""))
            body.append(
                _para_xml(
                    _run_xml("[질문]", bold=True, color="0F766E", size_half_pt=18),
                    before=40,
                    after=20,
                    keep_next=True,
                )
            )
            q_lines = [ln for ln in q_text.splitlines() if ln.strip()] or [q_text]
            for ln in q_lines:
                body.append(
                    _para_xml(
                        _inline_runs_xml(ln.strip(), size_half_pt=20),
                        before=0,
                        after=30,
                        left_indent=180,
                        fill="F8FAFC",
                        border_left=("15968C", 12, 8),
                    )
                )

            # 답변 또는 오류 영역
            if data is None:
                body.append(
                    _para_xml(
                        _run_xml("[답변] ", bold=True, color="64748B", size_half_pt=18)
                        + _run_xml("응답 데이터가 없습니다.", color="64748B", size_half_pt=19),
                        before=60,
                        after=60,
                    )
                )
            elif "answer" not in data:
                body.append(
                    _para_xml(
                        _run_xml("[오류]", bold=True, color="B91C1C", size_half_pt=18),
                        before=60,
                        after=20,
                        keep_next=True,
                    )
                )
                body.append(
                    _para_xml(
                        _run_xml(_clean_text(data.get("error", "알 수 없는 오류")), color="991B1B", size_half_pt=19),
                        before=0,
                        after=60,
                        left_indent=180,
                        fill="FEF2F2",
                        border_left=("DC2626", 12, 8),
                    )
                )
            else:
                body.append(
                    _para_xml(
                        _run_xml("[답변]", bold=True, color="334155", size_half_pt=18),
                        before=60,
                        after=25,
                        keep_next=True,
                    )
                )
                body.extend(_markdown_paragraphs_xml(data.get("answer", "")))

                codes = data.get("evidence_codes") or []
                if codes:
                    body.append(
                        _para_xml(
                            _run_xml("인용 근거: ", bold=True, color="475569", size_half_pt=17)
                            + _run_xml(", ".join(str(c) for c in codes), color="475569", size_half_pt=17),
                            before=40,
                            after=20,
                        )
                    )
                trace = data.get("trace") or {}
                q_path = trace.get("q_path") or []
                if q_path:
                    body.append(
                        _para_xml(
                            _run_xml("결정 경로: ", bold=True, color="475569", size_half_pt=17)
                            + _run_xml(" → ".join(_clean_text(step) for step in q_path), color="475569", size_half_pt=17),
                            before=0,
                            after=25,
                        )
                    )
                rejected = trace.get("rejected_alternatives") or []
                if rejected:
                    body.append(
                        _para_xml(
                            _run_xml("탈락한 대안: ", bold=True, color="475569", size_half_pt=17)
                            + _run_xml(" / ".join(_clean_text(alt) for alt in rejected), color="475569", size_half_pt=17),
                            before=0,
                            after=20,
                        )
                    )
                if trace.get("counterexample"):
                    body.append(
                        _para_xml(
                            _run_xml("반례: ", bold=True, color="475569", size_half_pt=17)
                            + _run_xml(_clean_text(trace["counterexample"]), color="475569", size_half_pt=17),
                            before=0,
                            after=20,
                        )
                    )
                conflicts = trace.get("conflicts") or []
                if conflicts:
                    body.append(
                        _para_xml(
                            _run_xml("충돌 경고: ", bold=True, color="B45309", size_half_pt=17)
                            + _run_xml(" / ".join(_clean_text(c) for c in conflicts), color="92400E", size_half_pt=17),
                            before=0,
                            after=25,
                        )
                    )

                # 판별 과정 그림 · 실행 순서 · 단계별 사용 데이터 상세
                views = (trace.get("diagrams") or {}).get("views") or []
                for v_idx, view in enumerate(views, start=1):
                    status_label = _STATUS_LABELS.get(view.get("status") or "", "")
                    if len(views) > 1:
                        intent_label = _INTENT_LABELS.get(view.get("intent") or "", "작업")
                        sec_title = f"[판별 과정 · 작업 {v_idx}: {intent_label}]"
                    else:
                        sec_title = "[판별 과정 · 실행 순서 상세]"
                    if status_label:
                        sec_title += f" · {status_label}"
                    body.append(
                        _para_xml(
                            _run_xml(sec_title, bold=True, color="0F766E", size_half_pt=19),
                            before=90,
                            after=35,
                            border_bottom=("CBD5E1", 6, 4),
                            keep_next=True,
                        )
                    )

                    for key, label in (("execution", "전체 실행 경로 그림"), ("judgment", "판정 과정 그림")):
                        svg = view.get(key)
                        if not svg:
                            continue
                        body.append(
                            _para_xml(
                                _run_xml(label, bold=True, color="334155", size_half_pt=18),
                                before=40,
                                after=15,
                                keep_next=True,
                            )
                        )
                        body.append(_embed_svg(svg, f"문의 #{turn_no} {label}"))

                    steps = view.get("steps") or []
                    if steps:
                        body.append(
                            _para_xml(
                                _run_xml("실행 순서: ", bold=True, color="334155", size_half_pt=18)
                                + _run_xml(" → ".join(_clean_text(s) for s in steps), color="1E293B", size_half_pt=18),
                                before=40,
                                after=35,
                            )
                        )

                    details = view.get("step_details") or trace.get("step_details") or {}
                    nodes = view.get("nodes") or []
                    body.extend(_step_details_xml(nodes, steps, details))

    rels = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    ]
    for rel_id, archive_path, _ in media_items:
        target = archive_path.removeprefix("word/")
        rels.append(
            f'<Relationship Id="{rel_id}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="{target}"/>'
        )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(rels)}"
        "</Relationships>"
    )

    sect_pr = (
        "<w:sectPr>"
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="708" w:footer="708" w:gutter="0"/>'
        "</w:sectPr>"
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f"<w:body>{''.join(body)}{sect_pr}</w:body>"
        "</w:document>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _ROOT_RELS_XML)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        zf.writestr("word/styles.xml", _STYLES_XML)
        zf.writestr("word/document.xml", document_xml)
        for _, archive_path, png_bytes in media_items:
            zf.writestr(archive_path, png_bytes)
    return buf.getvalue()
