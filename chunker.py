"""
Step 2 — Text Chunking
Splits page text into overlapping word-level chunks so that ideas
spanning a chunk boundary are not completely lost.

Why overlapping chunks?
  Imagine a key sentence sits right at the end of chunk 3 and the start
  of chunk 4. Without overlap, retrieving chunk 3 gives only half the
  context and chunk 4 gives the other half. With an overlap window, at
  least one chunk contains the complete sentence.
"""

from typing import List, Dict


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = 300,
    overlap: int = 50,
    min_words: int = 20,
) -> List[Dict]:
    """
    Convert a list of pages into overlapping text chunks.

    Args:
        pages:      Output of pdf_extractor (list of {page_number, text}).
        chunk_size: Target number of words per chunk.
        overlap:    Number of words shared between consecutive chunks.
        min_words:  Discard chunks with fewer words than this threshold.

    Returns:
        List of chunk dicts:
            - chunk_id    (int)
            - text        (str)
            - page_number (int)
            - word_count  (int)
    """
    chunks: List[Dict] = []
    chunk_id = 0
    step = max(1, chunk_size - overlap)

    for page in pages:
        words = page["text"].split()

        if not words:
            continue

        for start in range(0, len(words), step):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]

            if len(chunk_words) < min_words:
                break  # tail fragment too small — skip

            chunks.append({
                "chunk_id": chunk_id,
                "text": " ".join(chunk_words),
                "page_number": page["page_number"],
                "word_count": len(chunk_words),
            })
            chunk_id += 1

            if end == len(words):
                break  # reached end of this page

    return chunks
