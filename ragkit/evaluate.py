"""Retrieval evaluation: measure whether the right source comes back, before tuning prompts.

Golden set format (JSONL), one question per line:
  {"question": "How much are tuition fees?", "expected": "fees"}
`expected` is a substring that must appear in a retrieved chunk's source URL/path (or text,
with "match": "text"). No API calls: this only scores retrieval.

Metrics
  hit@k   share of questions with at least one correct chunk in the top k
  MRR     mean of 1/rank of the first correct chunk (0 if none), rewards ranking it first
"""
import json


def is_hit(chunk, expected, match="source"):
    hay = chunk.text if match == "text" else chunk.source
    return expected.lower() in hay.lower()


def evaluate(retriever, golden_path, k=6):
    rows = [json.loads(l) for l in open(golden_path) if l.strip()]
    hits, rr, misses = 0, 0.0, []
    for row in rows:
        results = retriever.search(row["question"], top_k=k)
        rank = next((i for i, c in enumerate(results, 1)
                     if is_hit(c, row["expected"], row.get("match", "source"))), None)
        if rank:
            hits += 1
            rr += 1.0 / rank
        else:
            misses.append(row["question"])
    n = len(rows) or 1
    return {"questions": len(rows), f"hit@{k}": hits / n, "mrr": rr / n, "misses": misses}
