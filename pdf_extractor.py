"""
Step 1 — PDF Text Extraction
Uses PyMuPDF (fitz) for robust text extraction page-by-page.
PyMuPDF handles a much wider range of PDF encodings than PyPDF2.
"""

import fitz  # PyMuPDF
from typing import List, Dict


def extract_text_from_bytes(pdf_bytes: bytes) -> List[Dict]:
    """
    Extract text from PDF bytes (used with Streamlit's file uploader).

    Args:
        pdf_bytes: Raw PDF content as bytes.

    Returns:
        List of dicts, one per non-empty page:
            - page_number (int, 1-indexed)
            - text        (str)
    """
    pages: List[Dict] = []

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        text = page.get_text("text")  # plain text, preserving layout order

        if text.strip():
            pages.append({
                "page_number": page_idx + 1,
                "text": text.strip(),
            })

    doc.close()
    return pages


def extract_text_from_path(pdf_path: str) -> List[Dict]:
    """
    Extract text from a PDF file on disk.

    Args:
        pdf_path: Absolute or relative path to the PDF.

    Returns:
        Same format as extract_text_from_bytes.
    """
    with open(pdf_path, "rb") as f:
        return extract_text_from_bytes(f.read())
