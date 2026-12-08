"""Multi-format parsers including 3-tier PDF cascade (native -> low_level -> OCR) and table preservation."""

from __future__ import annotations

import ast
import csv
import io
import json
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl
import pymupdf
from defusedxml import ElementTree as DefusedET
from lxml import html as lxml_html
from pptx import Presentation

OCRCallable = Callable[[bytes, int], str]


@dataclass
class ParsedSegment:
    """Logical parsed section, page, or intact table from a document."""

    text: str
    page: int | None = None
    section_path: str = ""
    is_table: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Structured parse output ready for quality gates and chunking."""

    segments: list[ParsedSegment]
    mime_type: str = "text/plain"
    parser_tier_used: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)


def _garbled_ratio(text: str) -> float:
    if not text:
        return 1.0
    bad = sum(1 for ch in text if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t"))
    return bad / len(text)


def _format_markdown_table(rows: list[list[Any]]) -> str:
    cleaned_rows = [[str(cell if cell is not None else "").replace("\n", " ").strip() for cell in row] for row in rows]
    cleaned_rows = [r for r in cleaned_rows if any(c for c in r)]
    if not cleaned_rows:
        return ""
    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in padded[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def parse_pdf_bytes(
    data: bytes,
    *,
    cascade: list[str] | None = None,
    ocr_dpi: int = 150,
    ocr_fn: OCRCallable | None = None,
) -> ParsedDocument:
    """Parse PDF bytes using the 3-tier cascade: native -> low_level -> local OCR."""
    tiers = cascade or ["native", "low_level", "ocr"]
    segments: list[ParsedSegment] = []
    tiers_used: set[str] = set()
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        for page_idx, page in enumerate(doc, start=1):
            page_text = ""
            page_tier = "native"

            # Tier 1: native fast text extraction
            if "native" in tiers:
                candidate = page.get_text("text").strip()
                if len(candidate) >= 20 and _garbled_ratio(candidate) <= 0.15:
                    page_text = candidate
                    page_tier = "native"

            # Tier 2: low-level block/span extraction for odd font encodings/layouts
            if not page_text and "low_level" in tiers:
                blocks = page.get_text("blocks")
                block_texts = [
                    str(b[4]).strip()
                    for b in sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
                    if len(b) > 4 and str(b[4]).strip()
                ]
                candidate_ll = "\n\n".join(block_texts).strip()
                if len(candidate_ll) >= 20 and _garbled_ratio(candidate_ll) <= 0.25:
                    page_text = candidate_ll
                    page_tier = "low_level"

            # Tier 3: OCR on rendered page image
            if not page_text and "ocr" in tiers:
                pix = page.get_pixmap(dpi=ocr_dpi)
                img_bytes = pix.tobytes("png")
                if ocr_fn is not None:
                    ocr_text = ocr_fn(img_bytes, page_idx).strip()
                    if ocr_text:
                        page_text = ocr_text
                        page_tier = "ocr"

            # Extract intact tables when PyMuPDF finds them
            if hasattr(page, "find_tables"):
                try:
                    found_tables = page.find_tables()
                    for t_idx, table in enumerate(found_tables.tables, start=1):
                        md_tbl = _format_markdown_table(table.extract())
                        if md_tbl:
                            segments.append(
                                ParsedSegment(
                                    text=md_tbl,
                                    page=page_idx,
                                    section_path=f"Page {page_idx} > Table {t_idx}",
                                    is_table=True,
                                )
                            )
                except Exception:
                    pass

            if page_text:
                tiers_used.add(page_tier)
                segments.append(
                    ParsedSegment(
                        text=page_text,
                        page=page_idx,
                        section_path=f"Page {page_idx}",
                        is_table=False,
                    )
                )
    finally:
        doc.close()

    summary_tier = (
        "ocr"
        if "ocr" in tiers_used
        else ("low_level" if "low_level" in tiers_used else "native")
    )
    return ParsedDocument(
        segments=segments,
        mime_type="application/pdf",
        parser_tier_used=summary_tier,
        metadata={"tiers_used": sorted(tiers_used)},
    )


_MD_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_MD_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def parse_markdown_text(text: str) -> ParsedDocument:
    """Parse Markdown preserving header hierarchy breadcrumbs and keeping tables intact."""
    segments: list[ParsedSegment] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    table_buf: list[str] = []

    def current_section() -> str:
        return " > ".join(title for _, title in heading_stack)

    def flush_prose() -> None:
        joined = "\n".join(buf).strip()
        buf.clear()
        if joined:
            segments.append(ParsedSegment(text=joined, section_path=current_section(), is_table=False))

    def flush_table() -> None:
        joined = "\n".join(table_buf).strip()
        table_buf.clear()
        if joined:
            segments.append(ParsedSegment(text=joined, section_path=current_section(), is_table=True))

    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            flush_table()
            buf.append(line)
            continue

        if not in_fence:
            h_match = _MD_HEADER_RE.match(line)
            if h_match:
                flush_table()
                flush_prose()
                level = len(h_match.group(1))
                title = h_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

            if _MD_TABLE_LINE_RE.match(line):
                flush_prose()
                table_buf.append(line)
                continue
            elif table_buf:
                flush_table()

        buf.append(line)

    flush_table()
    flush_prose()
    return ParsedDocument(segments=segments, mime_type="text/markdown", parser_tier_used="markdown")


def parse_html_text(text: str) -> ParsedDocument:
    """Parse HTML stripping scripts/nav and preserving headings and intact tables."""
    tree = lxml_html.fromstring(text or "<html></html>")
    for bad_tag in tree.xpath("//script|//style|//noscript|//nav|//footer"):
        parent = bad_tag.getparent()
        if parent is not None:
            parent.remove(bad_tag)

    segments: list[ParsedSegment] = []
    heading_stack: list[tuple[int, str]] = []
    prose_buf: list[str] = []

    def current_section() -> str:
        return " > ".join(t for _, t in heading_stack)

    def flush_prose() -> None:
        joined = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if joined:
            segments.append(ParsedSegment(text=joined, section_path=current_section(), is_table=False))

    for elem in tree.iter():
        tag = str(elem.tag).lower() if isinstance(elem.tag, str) else ""
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            flush_prose()
            level = int(tag[1])
            title = " ".join(elem.itertext()).strip()
            if title:
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
        elif tag == "table":
            flush_prose()
            rows: list[list[str]] = []
            for tr in elem.xpath(".//tr"):
                cells = [" ".join(c.itertext()).strip() for c in tr.xpath("./th|./td")]
                if cells:
                    rows.append(cells)
            md_tbl = _format_markdown_table(rows)
            if md_tbl:
                segments.append(
                    ParsedSegment(text=md_tbl, section_path=current_section(), is_table=True)
                )
        elif tag in {"p", "li", "blockquote", "pre"}:
            # Skip elements nested inside a table already extracted
            if any(anc.tag == "table" for anc in elem.iterancestors()):
                continue
            txt = " ".join(elem.itertext()).strip()
            if txt:
                prose_buf.append(txt)

    flush_prose()
    if not segments:
        fallback = " ".join(tree.itertext()).strip()
        if fallback:
            segments.append(ParsedSegment(text=fallback))
    return ParsedDocument(segments=segments, mime_type="text/html", parser_tier_used="html")


def parse_python_code(text: str, filename: str) -> ParsedDocument:
    """AST-aware Python parser preserving class/function boundaries."""
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ParsedDocument(
            segments=[ParsedSegment(text=text, section_path=filename)],
            mime_type="text/x-python",
            parser_tier_used="code_fallback",
        )

    segments: list[ParsedSegment] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            start = max(0, (node.lineno or 1) - 1)
            end = node.end_lineno or len(lines)
            snippet = "\n".join(lines[start:end]).strip()
            if snippet:
                segments.append(ParsedSegment(text=snippet, section_path=node.name))
    if not segments and text.strip():
        segments.append(ParsedSegment(text=text.strip(), section_path=filename))
    return ParsedDocument(segments=segments, mime_type="text/x-python", parser_tier_used="code_ast")


def parse_docx_bytes(data: bytes) -> ParsedDocument:
    """Parse DOCX XML safely via defusedxml without external dependencies."""
    segments: list[ParsedSegment] = []
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "word/document.xml" not in zf.namelist():
            return ParsedDocument(segments=[], mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", parser_tier_used="docx")
        root = DefusedET.fromstring(zf.read("word/document.xml"))

    body = root.find("w:body", ns)
    if body is None:
        return ParsedDocument(segments=[], mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", parser_tier_used="docx")

    para_buf: list[str] = []
    for child in body:
        local = child.tag.split("}")[-1]
        if local == "p":
            txt = "".join(t.text or "" for t in child.findall(".//w:t", ns)).strip()
            if txt:
                para_buf.append(txt)
        elif local == "tbl":
            if para_buf:
                segments.append(ParsedSegment(text="\n\n".join(para_buf)))
                para_buf.clear()
            rows: list[list[str]] = []
            for tr in child.findall("./w:tr", ns):
                row_cells: list[str] = []
                for tc in tr.findall("./w:tc", ns):
                    cell_txt = " ".join(
                        "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                        for p in tc.findall(".//w:p", ns)
                    ).strip()
                    row_cells.append(cell_txt)
                if row_cells:
                    rows.append(row_cells)
            md_tbl = _format_markdown_table(rows)
            if md_tbl:
                segments.append(ParsedSegment(text=md_tbl, is_table=True))

    if para_buf:
        segments.append(ParsedSegment(text="\n\n".join(para_buf)))
    return ParsedDocument(
        segments=segments,
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        parser_tier_used="docx",
    )


def parse_pptx_bytes(data: bytes) -> ParsedDocument:
    """Parse PPTX slides including titles, text shapes, tables, and speaker notes."""
    prs = Presentation(io.BytesIO(data))
    segments: list[ParsedSegment] = []
    for idx, slide in enumerate(prs.slides, start=1):
        title = ""
        if slide.shapes.title and slide.shapes.title.text:
            title = slide.shapes.title.text.strip()
        section = f"Slide {idx}: {title}" if title else f"Slide {idx}"
        texts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
                if txt:
                    texts.append(txt)
            if shape.has_table:
                tbl_rows = [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]
                md_tbl = _format_markdown_table(tbl_rows)
                if md_tbl:
                    segments.append(
                        ParsedSegment(text=md_tbl, page=idx, section_path=section, is_table=True)
                    )
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                texts.append(f"Notes: {notes}")
        if texts:
            segments.append(
                ParsedSegment(text="\n\n".join(texts), page=idx, section_path=section, is_table=False)
            )
    return ParsedDocument(
        segments=segments,
        mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        parser_tier_used="pptx",
    )


def parse_xlsx_bytes(data: bytes) -> ParsedDocument:
    """Parse XLSX workbooks keeping each sheet intact as structured table segments."""
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    segments: list[ParsedSegment] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [list(row) for row in ws.iter_rows(values_only=True)]
            md_tbl = _format_markdown_table(rows)
            if md_tbl:
                segments.append(
                    ParsedSegment(text=md_tbl, section_path=sheet_name, is_table=True)
                )
    finally:
        wb.close()
    return ParsedDocument(
        segments=segments,
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        parser_tier_used="xlsx",
    )


def parse_document_content(
    content: str | bytes,
    *,
    filename: str = "document.txt",
    mime_type: str | None = None,
    pdf_cascade: list[str] | None = None,
    ocr_dpi: int = 150,
    ocr_fn: OCRCallable | None = None,
) -> ParsedDocument:
    """Dispatch document content to the appropriate format parser."""
    ext = Path(filename).suffix.lower()
    mtype = (mime_type or "").lower()

    if ext == ".pdf" or mtype == "application/pdf":
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return parse_pdf_bytes(raw, cascade=pdf_cascade, ocr_dpi=ocr_dpi, ocr_fn=ocr_fn)

    if ext == ".docx" or "wordprocessingml" in mtype:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return parse_docx_bytes(raw)

    if ext == ".pptx" or "presentationml" in mtype:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return parse_pptx_bytes(raw)

    if ext == ".xlsx" or "spreadsheetml" in mtype:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return parse_xlsx_bytes(raw)

    text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content

    if ext in {".md", ".markdown"} or mtype == "text/markdown":
        return parse_markdown_text(text)

    if ext in {".html", ".htm"} or mtype == "text/html":
        return parse_html_text(text)

    if ext == ".py":
        return parse_python_code(text, filename)

    if ext == ".csv" or mtype == "text/csv":
        rows = list(csv.reader(io.StringIO(text)))
        md_tbl = _format_markdown_table(rows)
        segs = [ParsedSegment(text=md_tbl, is_table=True)] if md_tbl else []
        return ParsedDocument(segments=segs, mime_type="text/csv", parser_tier_used="csv")

    if ext in {".json", ".jsonl"} or mtype == "application/json":
        try:
            if ext == ".jsonl":
                objs = [json.loads(line) for line in text.splitlines() if line.strip()]
                pretty = "\n".join(json.dumps(obj, ensure_ascii=False) for obj in objs)
            else:
                pretty = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pretty = text
        return ParsedDocument(
            segments=[ParsedSegment(text=pretty)] if pretty.strip() else [],
            mime_type="application/json",
            parser_tier_used="json",
        )

    segs = [ParsedSegment(text=text.strip())] if text.strip() else []
    return ParsedDocument(segments=segs, mime_type=mime_type or "text/plain", parser_tier_used="text")
