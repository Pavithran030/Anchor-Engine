"""Multi-format parsers including 3-tier PDF cascade (native -> low_level -> OCR) and table preservation."""

from __future__ import annotations

import ast
import csv
import importlib
import importlib.util
import io
import json
import logging
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl
from defusedxml import ElementTree as DefusedET
from lxml import etree
from lxml import html as lxml_html
from pptx import Presentation
from pypdf import PdfReader, PdfWriter

from anchor.core.errors import IngestionError

OCRCallable = Callable[[bytes, int], str]
RenderPageCallable = Callable[[bytes, int, int], bytes]

logger = logging.getLogger("anchor.ingest.parsers")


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


def _parse_pdf_pypdf(
    data: bytes,
    *,
    tiers: list[str],
    ocr_dpi: int,
    ocr_fn: OCRCallable | None,
    render_page_fn: RenderPageCallable | None,
) -> ParsedDocument:
    """Default permissive BSD-3-Clause PDF cascade via pypdf (Apache-2.0 compatible)."""
    segments: list[ParsedSegment] = []
    tiers_used: set[str] = set()
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        # Many "protected" PDFs only carry an owner password; an empty user password opens them.
        try:
            if not reader.decrypt(""):
                raise IngestionError("PDF is password-protected")
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError("PDF is password-protected or uses unsupported encryption") from exc

    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = ""
        page_tier = "native"

        # Tier 1: fast native text extraction
        if "native" in tiers:
            candidate = (page.extract_text() or "").strip()
            if len(candidate) >= 20 and _garbled_ratio(candidate) <= 0.15:
                page_text = candidate
                page_tier = "native"

        # Tier 2: layout-mode extraction for multi-column / spaced PDFs
        if not page_text and "low_level" in tiers:
            try:
                candidate_ll = (page.extract_text(extraction_mode="layout") or "").strip()
            except Exception:
                candidate_ll = (page.extract_text() or "").strip()
            if len(candidate_ll) >= 20 and _garbled_ratio(candidate_ll) <= 0.25:
                page_text = candidate_ll
                page_tier = "low_level"

        # Tier 3: OCR via embedded PDF page images, custom page renderer, or single-page bytes
        if not page_text and "ocr" in tiers and ocr_fn is not None:
            ocr_chunks: list[str] = []
            try:
                images = list(getattr(page, "images", []) or [])
            except Exception:
                images = []
            for img in images[:4]:
                raw_img = getattr(img, "data", b"")
                if raw_img:
                    txt = ocr_fn(raw_img, page_idx).strip()
                    if txt:
                        ocr_chunks.append(txt)
            if not ocr_chunks:
                if render_page_fn is not None:
                    rendered = render_page_fn(data, page_idx, ocr_dpi)
                    txt = ocr_fn(rendered, page_idx).strip() if rendered else ""
                else:
                    single_buf = io.BytesIO()
                    writer = PdfWriter()
                    writer.add_page(page)
                    writer.write(single_buf)
                    txt = ocr_fn(single_buf.getvalue(), page_idx).strip()
                if txt:
                    ocr_chunks.append(txt)
            if ocr_chunks:
                page_text = "\n\n".join(ocr_chunks)
                page_tier = "ocr"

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

    summary_tier = (
        "ocr"
        if "ocr" in tiers_used
        else ("low_level" if "low_level" in tiers_used else "native")
    )
    return ParsedDocument(
        segments=segments,
        mime_type="application/pdf",
        parser_tier_used=summary_tier,
        metadata={"tiers_used": sorted(tiers_used), "pdf_engine": "pypdf"},
    )


def _parse_pdf_pymupdf(
    data: bytes,
    *,
    tiers: list[str],
    ocr_dpi: int,
    ocr_fn: OCRCallable | None,
) -> ParsedDocument:
    """Optional AGPL-3.0 / commercial PyMuPDF PDF cascade when explicitly opted in."""
    pymupdf = importlib.import_module("pymupdf")
    segments: list[ParsedSegment] = []
    tiers_used: set[str] = set()
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        for page_idx, page in enumerate(doc, start=1):
            page_text = ""
            page_tier = "native"

            if "native" in tiers:
                candidate = page.get_text("text").strip()
                if len(candidate) >= 20 and _garbled_ratio(candidate) <= 0.15:
                    page_text = candidate
                    page_tier = "native"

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

            if not page_text and "ocr" in tiers:
                pix = page.get_pixmap(dpi=ocr_dpi)
                img_bytes = pix.tobytes("png")
                if ocr_fn is not None:
                    ocr_text = ocr_fn(img_bytes, page_idx).strip()
                    if ocr_text:
                        page_text = ocr_text
                        page_tier = "ocr"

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
                    logger.debug("PDF table extraction failed on a page; continuing", exc_info=True)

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
        metadata={"tiers_used": sorted(tiers_used), "pdf_engine": "pymupdf"},
    )


def parse_pdf_bytes(
    data: bytes,
    *,
    cascade: list[str] | None = None,
    ocr_dpi: int = 150,
    ocr_fn: OCRCallable | None = None,
    pdf_engine: str = "pypdf",
    render_page_fn: RenderPageCallable | None = None,
) -> ParsedDocument:
    """Parse PDF bytes using permissive pypdf (default) or optional pymupdf engine."""
    tiers = cascade or ["native", "low_level", "ocr"]
    if pdf_engine == "pymupdf":
        try:
            return _parse_pdf_pymupdf(data, tiers=tiers, ocr_dpi=ocr_dpi, ocr_fn=ocr_fn)
        except ImportError as exc:
            raise ImportError(
                "pdf_engine='pymupdf' requires optional extra 'anchor-rag[pdf-agpl]' "
                "(AGPL-3.0 / commercial license)."
            ) from exc
    if pdf_engine == "auto" and importlib.util.find_spec("pymupdf") is not None:
        return _parse_pdf_pymupdf(data, tiers=tiers, ocr_dpi=ocr_dpi, ocr_fn=ocr_fn)
    return _parse_pdf_pypdf(
        data,
        tiers=tiers,
        ocr_dpi=ocr_dpi,
        ocr_fn=ocr_fn,
        render_page_fn=render_page_fn,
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
    if not text or not text.strip():
        return ParsedDocument(segments=[], mime_type="text/html", parser_tier_used="html")
    try:
        # Parse bytes so XHTML documents with an <?xml encoding=...?> declaration are accepted.
        tree = lxml_html.fromstring(text.encode("utf-8"), parser=lxml_html.HTMLParser(encoding="utf-8"))
    except (etree.ParserError, ValueError):
        return ParsedDocument(segments=[], mime_type="text/html", parser_tier_used="html")
    for bad_tag in tree.xpath("//script|//style|//noscript|//nav|//footer"):
        parent = bad_tag.getparent()
        if parent is not None:
            bad_tag.drop_tree()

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

    def visit(elem: Any) -> None:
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
        elif isinstance(elem.tag, str):
            if elem.text and elem.text.strip():
                prose_buf.append(elem.text.strip())
            for child in elem:
                visit(child)
                if child.tail and child.tail.strip():
                    prose_buf.append(child.tail.strip())

    visit(tree)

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
    cursor = 0
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            preamble = "\n".join(lines[cursor:start]).strip()
            if preamble:
                segments.append(ParsedSegment(text=preamble, section_path=filename))
            end = node.end_lineno or len(lines)
            cursor = end
            snippet = "\n".join(lines[start:end]).strip()
            if snippet:
                segments.append(ParsedSegment(text=snippet, section_path=node.name))
    remainder = "\n".join(lines[cursor:]).strip()
    if remainder:
        segments.append(ParsedSegment(text=remainder, section_path=filename))
    return ParsedDocument(segments=segments, mime_type="text/x-python", parser_tier_used="code_ast")


MAX_ZIP_ENTRIES = 10_000
MAX_ZIP_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_ZIP_COMPRESSION_RATIO = 200


def ensure_safe_zip_container(data: bytes) -> None:
    """Reject Office containers that look like zip bombs before any parser inflates them.

    Declared uncompressed sizes are trustworthy upper bounds because ``zipfile`` refuses to
    inflate more bytes than an entry declares (and verifies CRCs).
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
    except zipfile.BadZipFile as exc:
        raise IngestionError("Malformed Office document (invalid zip container)") from exc
    if len(infos) > MAX_ZIP_ENTRIES:
        raise IngestionError(f"Office document has too many entries ({len(infos)})")
    total = sum(max(0, i.file_size) for i in infos)
    if total > MAX_ZIP_UNCOMPRESSED_BYTES:
        raise IngestionError(f"Office document inflates to {total} bytes, over the safety limit")
    for info in infos:
        if (
            info.file_size > 1024 * 1024
            and info.compress_size > 0
            and info.file_size / info.compress_size > MAX_ZIP_COMPRESSION_RATIO
        ):
            raise IngestionError("Office document entry has a suspicious compression ratio")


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
    pdf_engine: str = "pypdf",
) -> ParsedDocument:
    """Dispatch document content to the appropriate format parser."""
    ext = Path(filename).suffix.lower()
    mtype = (mime_type or "").lower()

    if ext == ".pdf" or mtype == "application/pdf":
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return parse_pdf_bytes(
            raw,
            cascade=pdf_cascade,
            ocr_dpi=ocr_dpi,
            ocr_fn=ocr_fn,
            pdf_engine=pdf_engine,
        )

    if ext == ".docx" or "wordprocessingml" in mtype:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        ensure_safe_zip_container(raw)
        return parse_docx_bytes(raw)

    if ext == ".pptx" or "presentationml" in mtype:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        ensure_safe_zip_container(raw)
        return parse_pptx_bytes(raw)

    if ext == ".xlsx" or "spreadsheetml" in mtype:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        ensure_safe_zip_container(raw)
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
