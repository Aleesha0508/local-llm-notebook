import sys
import time
from pathlib import Path
from src.ingestion import load_document
from src.chunking import chunk_pages
from src.embeddings import embed_texts
from src.vector_store import VectorStore

path, question = Path(sys.argv[1]), sys.argv[2]

pages = load_document(path)
chunks = chunk_pages(pages)
print(f"pages: {len(pages)} | chunks: {len(chunks)} | avg chars: {sum(len(c['text']) for c in chunks)//len(chunks)}")

t = time.time()
vecs = embed_texts([c["text"] for c in chunks])
print(f"embedded {len(vecs)} chunks in {time.time()-t:.1f}s | shape {vecs.shape}")

store = VectorStore()
if not store.has_document(path.name):
    store.add(chunks, vecs)
print("indexed docs:", store.documents())

for hit in store.search(embed_texts([question], kind="query")[0], k=3):
    print(f"\n[{hit['score']:.3f}] {hit['source']} p.{hit['page']}\n{hit['text'][:250]}...")