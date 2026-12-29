# rag-assistant-kit

A small, readable toolkit for building a **retrieval-augmented conversational assistant**: scrape a website, store and index the content, retrieve the right passages with hybrid search, and answer with **Claude**, with citations back to the source.

It runs locally. You need only a Claude API key or sign-in for the answers; scraping, storage, embeddings and evaluation need no keys.

```
website / files ──> scrape + clean ──> chunk (heading-aware) ──> SQLite store
                                                                 ├─ FTS5 (BM25)
                                                                 └─ local embeddings
question ──> condense follow-up ──> hybrid search (BM25 + vectors, RRF) ──> rerank (optional)
         ──> Claude with cited documents ──> answer + sources
```

## Techniques covered

| Area | Technique | Code |
|---|---|---|
| Content acquisition | Polite crawler: robots.txt, sitemap, same-site scope, boilerplate stripping | `ragkit/scrape.py` |
| Content storage | SQLite with content hashing (skip unchanged), FTS5 index, embeddings, pruning of removed pages | `ragkit/store.py` |
| Chunking | Heading-aware, size-bounded, sentence splitting, overlap, heading path kept per chunk | `ragkit/chunking.py` |
| Retrieval | BM25 + local embeddings fused with Reciprocal Rank Fusion; at most N chunks per page | `ragkit/retrieve.py` |
| Reranking | Cross-encoder rerank of the top candidates (optional) | `ragkit/retrieve.py` |
| Conversation | Follow-up questions rewritten as standalone queries; append-only history with prompt caching | `ragkit/chat.py` |
| Grounding | Claude native citations on `document` blocks; answers only from the content | `ragkit/chat.py` |
| Guardrails | Replies "couldn't find it" without calling the model when nothing is retrieved; prompt-injection defence; refusal handling with server-side fallback | `ragkit/chat.py` |
| Evaluation | hit@k and MRR on a golden question set, with no API calls | `ragkit/evaluate.py` |

[`docs/techniques.md`](docs/techniques.md) explains each technique and its trade-offs.

## Quick start

```bash
git clone https://github.com/kushmehta16-oss/rag-assistant-kit && cd rag-assistant-kit
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[embeddings,pdf]"        # drop [embeddings] for keyword (BM25) search only

# 1. Add content: a website and/or local files
ragkit scrape https://example.com/help/ --max-pages 50
ragkit ingest examples/content

# 2. Check retrieval before involving the model
ragkit search "how much are international fees"
ragkit eval examples/golden.jsonl

# 3. Chat (uses Claude)
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
ragkit chat
```

Useful flags:
- `--db path.db` chooses which store to use.
- `--no-embeddings` uses keyword (BM25) search only.
- `search` / `chat` / `eval --rerank` turns on the cross-encoder reranker.
- `chat --no-fallbacks` turns off the server-side refusal fallback.
- `scrape --prune` drops pages that have disappeared from the site.

## Use it from Python

```python
from ragkit.store import Store
from ragkit.retrieve import Retriever, try_embedder
from ragkit.chat import Assistant

bot = Assistant(Retriever(Store("ragkit.db"), embedder=try_embedder()))
ans = bot.ask("Is accommodation guaranteed?")
print(ans.text)
for title, source, quote in ans.sources:
    print("-", title, source)
```

## Model and cost

- **Model:** answers use `claude-opus-5-6`. This model requires 30-day data retention on the API account.
- **Effort:** `medium` for answers and `low` for rewriting follow-up questions. Change both in `ragkit/chat.py`.
- **Caching:** automatic prompt caching keeps the cost of resending the conversation history low.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The tests run offline. They use a fake embedder and a fake Claude client, so they don't call any API or download any model.

## License

MIT
