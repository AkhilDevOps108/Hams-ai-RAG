from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from .text_utils import repair_text


def resolve_pdf_path(path: str) -> Path:
    raw = Path(path)
    if raw.exists():
        return raw

    # Docker compose mounts C:/Users/NACHIKETH/Downloads as /host_downloads.
    marker = "C:\\Users\\NACHIKETH\\Downloads\\"
    if path.startswith(marker):
        mounted = Path("/host_downloads") / path[len(marker):]
        if mounted.exists():
            return mounted

    raise FileNotFoundError(f"PDF not found: {path}")


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = repair_text(page.extract_text() or "")
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if text:
            pages.append((idx, text))
    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
    *,
    source: str,
    chunk_chars: int,
    chunk_overlap: int,
) -> list[dict]:
    chunks: list[dict] = []
    chunk_id = 0
    step = max(1, chunk_chars - chunk_overlap)
    for page_num, text in pages:
        for start in range(0, len(text), step):
            chunk = text[start:start + chunk_chars].strip()
            if len(chunk) < 80:
                continue
            chunks.append({
                "id": chunk_id,
                "source": source,
                "page": page_num,
                "text": chunk,
            })
            chunk_id += 1
    return chunks
