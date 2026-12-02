import sys
from src.vector_store import VectorStore
from src.embeddings import embed_texts
from src.rag import build_messages
from src.llm import chat

store = VectorStore()
q = sys.argv[1]
hits = store.search(embed_texts([q], kind="query")[0], 4)

for h in hits:
    print(f"[{h['score']:.3f}] {h['source']} p.{h['page']}: {h['text'][:120]}...")

msgs = build_messages(q, hits)
print(f"\nprompt ~{sum(len(m['content']) for m in msgs)//4} tokens (NUM_CTX must exceed this)")
print("\nRAW ANSWER (no threshold):\n" + chat(msgs))