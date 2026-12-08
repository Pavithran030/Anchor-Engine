"""Unit tests for 3-tier PDF cascade, Office/HTML/Markdown/Code parsers."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import openpyxl
import pymupdf
import pytest
from pptx import Presentation

from anchor.ingest.parsers import parse_document_content


@pytest.mark.unit
def test_pdf_three_tier_cascade_native_and_ocr_fallback() -> None:
    # 1. Native PDF
    doc_native = pymupdf.open()
    page = doc_native.new_page()
    page.insert_text((72, 72), "Anchor native PDF extraction test paragraph with clear text.")
    native_bytes = doc_native.tobytes()
    doc_native.close()

    parsed_native = parse_document_content(native_bytes, filename="report.pdf")
    assert parsed_native.parser_tier_used == "native"
    assert any("Anchor native PDF extraction" in seg.text for seg in parsed_native.segments)
    assert parsed_native.segments[0].page == 1

    # 2. Image-only / blank text layer PDF triggers OCR tier fallback
    doc_scanned = pymupdf.open()
    scanned_page = doc_scanned.new_page()
    # Draw a vector rectangle (simulating scanned image graphics with zero embedded text)
    scanned_page.draw_rect(pymupdf.Rect(50, 50, 300, 120), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    scanned_bytes = doc_scanned.tobytes()
    doc_scanned.close()

    ocr_calls: list[int] = []

    def fake_ocr(img_bytes: bytes, page_num: int) -> str:
        ocr_calls.append(page_num)
        assert len(img_bytes) > 100
        return "Recovered OCR text from scanned invoice page."

    parsed_ocr = parse_document_content(scanned_bytes, filename="scanned.pdf", ocr_fn=fake_ocr)
    assert ocr_calls == [1]
    assert parsed_ocr.parser_tier_used == "ocr"
    assert any("Recovered OCR text" in seg.text for seg in parsed_ocr.segments)


@pytest.mark.unit
def test_markdown_html_code_docx_pptx_xlsx_parsers(tmp_path: Path) -> None:
    # Markdown with headers and intact table
    md = "# Architecture\n\nIntro text.\n\n## Ports\n\n| Port | Purpose |\n|---|---|\n| Store | Persistence |\n| Embedder | Vectors |\n"
    parsed_md = parse_document_content(md, filename="arch.md")
    assert any(seg.is_table and "Store" in seg.text for seg in parsed_md.segments)
    assert any("Architecture > Ports" in seg.section_path for seg in parsed_md.segments)

    # HTML
    html = "<html><head><script>alert(1)</script></head><body><h1>Policy</h1><p>Keep keys safe.</p><table><tr><th>Env</th><th>Mode</th></tr><tr><td>prod</td><td>strict</td></tr></table></body></html>"
    parsed_html = parse_document_content(html, filename="policy.html")
    joined_html = "\n".join(s.text for s in parsed_html.segments)
    assert "alert(1)" not in joined_html
    assert "Keep keys safe." in joined_html
    assert any(s.is_table and "strict" in s.text for s in parsed_html.segments)

    # Python AST code parsing
    py_code = 'class AuthService:\n    """Handles auth."""\n    def login(self, user: str) -> bool:\n        return bool(user)\n'
    parsed_py = parse_document_content(py_code, filename="auth.py")
    assert any("AuthService" in s.section_path for s in parsed_py.segments)

    # XLSX
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "SLOs"
    ws.append(["Metric", "Target"])
    ws.append(["Cache Hit", "< 50ms"])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)
    parsed_xlsx = parse_document_content(xlsx_buf.getvalue(), filename="slos.xlsx")
    assert any(s.is_table and "Cache Hit" in s.text for s in parsed_xlsx.segments)

    # PPTX
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Q4 Goals"
    slide.placeholders[1].text = "Zero unhandled 500 errors"
    pptx_buf = io.BytesIO()
    prs.save(pptx_buf)
    parsed_pptx = parse_document_content(pptx_buf.getvalue(), filename="deck.pptx")
    assert any("Zero unhandled 500 errors" in s.text and s.page == 1 for s in parsed_pptx.segments)

    # Minimal DOCX zip XML
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello from DOCX body.</w:t></w:r></w:p></w:body>"
            "</w:document>",
        )
    parsed_docx = parse_document_content(docx_buf.getvalue(), filename="memo.docx")
    assert any("Hello from DOCX body." in s.text for s in parsed_docx.segments)
