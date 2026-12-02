from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # look for a natural boundary in the last 20% of the window
            lo = start + int(size * 0.8)
            cut = max(text.rfind("\n", lo, end), text.rfind(". ", lo, end))
            if cut != -1:
                end = cut + 1
            else:
                space = text.rfind(" ", lo, end)
                if space != -1:
                    end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        nxt = text.find(" ", start, end)       # snap forward to a word boundary
        if nxt != -1:
          start = nxt + 1
    return chunks


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Turn page dicts into chunk dicts: {text, source, page, chunk_id}."""
    chunks = []
    for page in pages:
        for i, piece in enumerate(split_text(page["text"])):
            chunks.append({
                "text": piece,
                "source": page["source"],
                "page": page["page"],
                "chunk_id": f'{page["source"]}:p{page["page"]}:c{i}',
            })
    return chunks