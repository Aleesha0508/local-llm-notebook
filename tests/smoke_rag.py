import sys
import time
from src.vector_store import VectorStore
from src.rag import answer_question
from src.summarizer import summarize_document

store = VectorStore()
mode, arg = sys.argv[1], sys.argv[2]
t = time.time()

if mode == "ask":
    res = answer_question(store, arg)
    print("\nANSWER:\n" + res["answer"])
    for s in res["sources"]:
        print(f"  [{s['id']}] {s['source']} p.{s['page']} (score {s['score']})")
else:  # summarize <filename>
    print("\nSUMMARY:\n" + summarize_document(store.get_chunks(arg)))

print(f"\nlatency: {time.time() - t:.1f}s")