"""Unit tests for 3-tier PDF cascade, Office/HTML/Markdown/Code parsers."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import openpyxl
import pytest
from PIL import Image
from pptx import Presentation

from anchor.ingest.parsers import parse_document_content


def _build_minimal_text_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing selectable text without AGPL libs."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_data = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
        + stream_data
        + b"endstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


@pytest.mark.unit
def test_pdf_three_tier_cascade_native_and_ocr_fallback() -> None:
    # 1. Native PDF parsed via permissive pypdf default
    native_bytes = _build_minimal_text_pdf(
        "Anchor native PDF extraction test paragraph with clear text."
    )

    parsed_native = parse_document_content(native_bytes, filename="report.pdf")
    assert parsed_native.parser_tier_used == "native"
    assert parsed_native.metadata.get("pdf_engine") == "pypdf"
    assert any("Anchor native PDF extraction" in seg.text for seg in parsed_native.segments)
    assert parsed_native.segments[0].page == 1

    # 2. Image-only scanned PDF triggers OCR tier fallback via embedded image extraction
    img_buf = io.BytesIO()
    Image.new("RGB", (240, 120), (235, 235, 235)).save(img_buf, format="PDF")
    scanned_bytes = img_buf.getvalue()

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
