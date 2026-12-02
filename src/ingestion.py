import re
from pathlib import Path
import pymupdf


def clean_text(text: str) -> str:
    """Normalize raw extracted text while keeping paragraph breaks."""
    text = text.replace("\x00", "").replace("\r\n", "\n")
    text = re.sub(r"-\n(\w)", r"\1", text)             # re-join hyphenated line breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)       # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(path: str | Path) -> list[dict]:
    """Return a list of {text, source, page} dicts, one per page."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages = []
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                text = clean_text(page.get_text())
                if text:
                    pages.append({"text": text, "source": path.name, "page": i})
        if not pages:
            raise ValueError(f"No extractable text in {path.name} (scanned PDF? needs OCR).")
        return pages

    if suffix == ".txt":
        text = clean_text(path.read_text(encoding="utf-8", errors="replace"))
        if not text:
            raise ValueError(f"{path.name} is empty.")
        return [{"text": text, "source": path.name, "page": 1}]

    raise ValueError(f"Unsupported file type: {suffix} (use .pdf or .txt)")