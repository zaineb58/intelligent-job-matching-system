import pymupdf as fitz
import pytest

from src.cv_parser import extract_text_from_pdf


def make_pdf(text: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def test_extract_text_from_pdf_reads_page_text():
    assert "Python and SQL" in extract_text_from_pdf(make_pdf("Python and SQL"))


@pytest.mark.parametrize("content", [b"", b"not a pdf"])
def test_extract_text_from_pdf_rejects_invalid_input(content):
    with pytest.raises(ValueError):
        extract_text_from_pdf(content)


def test_extract_text_from_pdf_rejects_image_only_document():
    with pytest.raises(ValueError, match="No selectable text"):
        extract_text_from_pdf(make_pdf(""))
