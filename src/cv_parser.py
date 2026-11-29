"""PDF CV text extraction."""

import pymupdf as fitz


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract readable text from a PDF or raise a clear input error."""
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            if document.is_encrypted:
                raise ValueError("The uploaded PDF is password-protected.")
            text = "\n".join(page.get_text() for page in document).strip()
        finally:
            document.close()
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError("The uploaded file is not a readable PDF.") from exc

    if not text:
        raise ValueError("No selectable text was found in the PDF.")
    return text
