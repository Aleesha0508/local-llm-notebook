from config import TOP_K, MIN_SCORE
from src.embeddings import embed_texts
from src.llm import chat

NOT_FOUND = "I couldn't find that in the uploaded documents."

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context excerpts provided. "
    "Do not use outside knowledge. Cite the excerpts you used like [1] or [2]. "
    "If the question asks for a title, name, number or date, copy it exactly as written in the excerpts. "
    f'Only if the excerpts truly do not contain the answer, reply exactly: "{NOT_FOUND}"'
)


def retrieve(store, question: str, k: int = TOP_K) -> list[dict]:
    hits = store.search(embed_texts([question], kind="query")[0], k)
    return [h for h in hits if h["score"] >= MIN_SCORE]   # drop weak matches


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] ({h['source']}, p.{h['page']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )
    user = f"Context excerpts:\n{context}\n\nQuestion: {question}\n\nAnswer (with citations):"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def answer_question(store, question: str) -> dict:
    hits = retrieve(store, question)
    if not hits:   # nothing relevant: skip the LLM entirely, can't hallucinate
        return {"answer": NOT_FOUND, "sources": []}
    answer = chat(build_messages(question, hits))
    if NOT_FOUND.lower() in answer.lower():
        return {"answer": NOT_FOUND, "sources": []}
    sources = [{"id": i, "source": h["source"], "page": h["page"],
                "score": round(h["score"], 3), "text": h["text"]}
               for i, h in enumerate(hits, 1)]
    return {"answer": answer, "sources": sources}