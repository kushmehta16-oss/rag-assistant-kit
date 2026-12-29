# RAG techniques for conversational assistants

Each section below names the problem, the technique, where it lives in `ragkit`, and the trade-offs.

## 1. Content acquisition: website scraping

**Problem.** The knowledge an assistant needs (fees, deadlines, policies) usually lives on a website that changes.

**Technique.** `ragkit/scrape.py` is a polite crawler:
- It reads `robots.txt` and waits between requests.
- It starts from `sitemap.xml` when there is one, and stays inside the start URL's host and path.
- It resolves links against the final URL after redirects.
- It strips navigation, footers, cookie banners and scripts, and keeps headings as `#` lines.

**Trade-offs.**
- It doesn't render JavaScript. For single-page-app sites, render with a headless browser (for example Playwright) and pass the resulting HTML to `html_to_text`.
- Check a site's terms before you crawl it, and crawl slowly.

## 2. Content storage

**Problem.** You need to re-sync content without re-embedding everything, remove pages that no longer exist, and search by keyword and by meaning.

**Technique.** `ragkit/store.py` keeps everything in one SQLite file:
- `documents` holds one row per source, with a SHA-256 content hash. Re-ingesting unchanged content is skipped, and changed content replaces its chunks.
- `chunks` stores the text, the heading path and a float32 embedding.
- `chunks_fts` is an FTS5 index, kept in sync by triggers, that gives BM25 keyword search.
- `scrape --prune` deletes stored pages that have disappeared from the site.

**Trade-offs.**
- Vector search is brute-force cosine similarity, which is fine up to roughly 100k chunks. Beyond that, move the vectors to an approximate-nearest-neighbour index (sqlite-vec, pgvector, FAISS) and keep the same interface.

## 3. Chunking

**Problem.** Chunks that are too large dilute relevance, and chunks that are too small lose context. Splitting in the middle of a section mixes topics.

**Technique.** `ragkit/chunking.py` works in four steps:
1. Split by heading, so a chunk never crosses a section.
2. Within a section, pack paragraphs up to `max_words`, about 220 words by default.
3. Split oversized paragraphs at sentence boundaries.
4. Carry `overlap_words` from the end of one chunk into the next, so an answer that spans a boundary can still be retrieved.

Each chunk keeps its heading path (for example "Admissions > Fees"). That path is added to the chunk before embedding, which helps short chunks match the right questions.

**Trade-offs.**
- Tune `max_words` with the evaluation set. FAQ-style content often works better with smaller chunks.

## 4. Embeddings (local, no key)

**Problem.** Keyword search misses paraphrases: "how much does it cost" against "tuition fees".

**Technique.** `ragkit/retrieve.py:Embedder` runs `sentence-transformers/all-MiniLM-L6-v2` locally with normalised vectors. It is optional: without it, ragkit uses BM25 only.

**Trade-offs.**
- Larger or multilingual models (for example `BAAI/bge-m3`) are more accurate but slower.
- Re-embed the whole store whenever you change the model.

## 5. Hybrid retrieval with Reciprocal Rank Fusion

**Problem.** BM25 and vector search each fail in different ways, and their scores aren't comparable.

**Technique.** Run both, then merge the two lists with Reciprocal Rank Fusion. Each chunk scores `1 / (60 + rank)` in every list it appears in, and the scores are added. This uses ranks only, so no score calibration is needed.

**Trade-offs.**
- It costs two searches per query, which is cheap at this scale.

## 6. Source diversity

**Problem.** One long page can fill every slot in the top results.

**Technique.** `dedupe_by_source` keeps at most N chunks per source (2 by default) before the final cut.

## 7. Reranking (optional)

**Problem.** Search that embeds the query and each chunk separately is fast but imprecise at the top of the list.

**Technique.** `Reranker` uses a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) that reads each (query, chunk) pair together, and re-sorts the top 30 candidates. Turn it on with `--rerank`.

**Trade-offs.**
- It adds about 50–300 ms per query on a CPU. Measure the gain with `ragkit eval` before keeping it on.

## 8. Conversational query condensing

**Problem.** A follow-up like "and for international students?" retrieves nothing useful on its own.

**Technique.** `Assistant.condense` asks Claude, at low effort, to rewrite the latest message as a standalone search query, using the last few turns. The first turn skips this step.

## 9. Grounded answers with native citations

**Problem.** Answers have to stay within the content, and users want to see where each claim came from.

**Technique.**
- Each retrieved chunk is sent to Claude as a `document` block with `citations: {enabled: true}`.
- The response's text blocks carry `citations` that point at the exact passage quoted, so the assistant can show sources.
- The system prompt tells Claude to answer from the documents only, and to say when the content doesn't cover the question.

## 10. Guardrails

- **No-context short-circuit:** if retrieval returns nothing, the assistant replies that it couldn't find anything, without calling the model.
- **Prompt-injection defence:** scraped pages can contain instructions. The system prompt marks document text as data only.
- **Refusals:** `stop_reason == "refusal"` is handled. By default, the request opts into Anthropic's server-side fallback (`fallbacks: "default"`), so a declined request is re-run on a fallback model. Turn this off with `--no-fallbacks`.

## 11. Conversation memory and cost

**Problem.** A multi-turn chat resends its history on every turn.

**Technique.**
- History is append-only: earlier turns, including the model's own response blocks, are sent back unchanged, which current Claude models require.
- Automatic prompt caching (`cache_control: {type: "ephemeral"}`) bills that repeated prefix at about a tenth of the normal input price.

**Trade-offs.**
- Very long sessions should start a fresh conversation, or use server-side compaction.

## 12. Retrieval evaluation

**Problem.** Without measurement, a change to chunking or retrieval is guesswork.

**Technique.**
- `ragkit eval golden.jsonl` scores retrieval only, with no API calls.
- It reports hit@k (did a correct chunk appear?) and MRR (how high did it rank?), and lists the questions that missed.
- Build the golden set from real user questions, and re-run it after every change to chunking, embeddings or reranking.

**Next steps beyond retrieval:**
- answer-level evaluations: faithfulness to the cited text, and whether the answer addresses the question
- a judge model checked against human labels
- tracking the "couldn't find it" rate in production as a content-gap signal
