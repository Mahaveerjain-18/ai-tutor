"""PDF -> clean text pages (handles 2-column layout, overprinted bold text, headers/footers)."""

import re

import pymupdf  # pip install pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def _dedupe_lines(text: str) -> str:
    """Bold text in this PDF is printed 5x ('Fig. 11.7:' repeated). Collapse repeats."""
    out = []
    for ln in (l.strip() for l in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_pages(pdf_path: str):
    """Return list of {"page": int, "text": str}. Raises ValueError for unreadable/scanned PDFs."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}")

    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    pages = []
    for i, page in enumerate(doc, start=1):
        mid = page.rect.width / 2
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]

        # reading order: left column top->bottom, then right column top->bottom
        # (a block that starts in the left half and is wide, e.g. a title, counts as left)
        def key(b):
            col = 0 if b[0] < mid - 20 else 1
            return (col, round(b[1]), b[0])

        blocks.sort(key=key)
        text = "\n".join(b[4] for b in blocks)
        text = _dedupe_lines(text)
        if text:
            pages.append({"page": i, "text": text})

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")
    return pages