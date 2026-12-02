import json
import statistics
import time
from src.vector_store import VectorStore
from src.rag import retrieve, answer_question, NOT_FOUND

store = VectorStore()
cases = json.load(open("tests/eval_set.json"))
latencies, retrieval_ok, answer_ok, refusal_ok = [], [], [], []

for c in cases:
    q = c["question"]
    t = time.time()
    res = answer_question(store, q)
    latencies.append(time.time() - t)

    if c["answerable"]:
        kw = c["keyword"].lower()
        hit = any(kw in h["text"].lower() for h in retrieve(store, q))
        good = kw in res["answer"].lower() and len(res["sources"]) > 0
        retrieval_ok.append(hit)
        answer_ok.append(good)
        print(f"{'PASS' if good else 'FAIL'} | retrieval={'hit' if hit else 'miss'} | {q}")
    else:
        refused = res["answer"] == NOT_FOUND
        refusal_ok.append(refused)
        print(f"{'PASS' if refused else 'FAIL'} | refusal | {q}")

def pct(x): return f"{100 * sum(x) / len(x):.0f}%" if x else "n/a"

print("\n--- RESULTS ---")
print(f"Retrieval hit rate (answerable):  {pct(retrieval_ok)}")
print(f"Answer contains expected fact:    {pct(answer_ok)}")
print(f"Correct refusal (unanswerable):   {pct(refusal_ok)}")
print(f"Latency: mean {statistics.mean(latencies):.1f}s | max {max(latencies):.1f}s")