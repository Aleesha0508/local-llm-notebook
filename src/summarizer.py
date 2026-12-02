from config import SUMMARY_WINDOW_CHARS
from src.llm import chat

MAP_PROMPT = ("Summarize the following text in 3-5 concise bullet points. "
              "Use only information in the text. Output only the bullets, no preamble.\n\n{text}")
FINAL_PROMPT = ("Summarize the content below: a 2-3 sentence overview, then key points as bullets. "
                "Use ONLY facts stated in the content; do not add or infer anything. "
                "Output only the summary, no preamble.\n\n{text}")


def _group(texts: list[str], limit: int) -> list[str]:
    """Pack texts into groups no longer than `limit` characters."""
    groups, cur, size = [], [], 0
    for t in texts:
        if cur and size + len(t) > limit:
            groups.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(t)
        size += len(t)
    if cur:
        groups.append("\n\n".join(cur))
    return groups


def _ask(prompt: str) -> str:
    return chat([{"role": "user", "content": prompt}])


def summarize_document(chunks: list[dict]) -> str:
    """Map-reduce: fits in one window -> one call; otherwise summarize groups
    (map), then merge summaries (reduce), repeating until it fits."""
    level = _group([c["text"] for c in chunks], SUMMARY_WINDOW_CHARS)
    if len(level) == 1:
        return _ask(FINAL_PROMPT.format(text=level[0]))
    while True:
        partials = [_ask(MAP_PROMPT.format(text=g)) for g in level]
        level = _group(partials, SUMMARY_WINDOW_CHARS)
        if len(level) == 1:
            return _ask(FINAL_PROMPT.format(text=level[0]))