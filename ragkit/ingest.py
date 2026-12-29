"""Ingestion: load local files or scraped pages, chunk, embed and store them."""
import os

from .chunking import chunk_text
from .scrape import crawl, html_to_text

TEXT_EXT = {".md", ".txt", ".markdown"}


def read_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXT:
        text = open(path, encoding="utf-8", errors="ignore").read()
        title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("#")), os.path.basename(path))
        return title, text
    if ext in (".html", ".htm"):
        title, text = html_to_text(open(path, encoding="utf-8", errors="ignore").read())
        return title or os.path.basename(path), text
    if ext == ".pdf":
        from pypdf import PdfReader  # optional dependency
        pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        return os.path.basename(path), "\n\n".join(pages)
    return None, None


def _store(store, embedder, source, title, text, max_words, overlap):
    chunks = chunk_text(text, max_words=max_words, overlap_words=overlap)
    if not chunks:
        return "empty"
    vectors = None
    if embedder is not None:
        # Prepend title and heading: short chunks embed better with their context.
        vectors = embedder.embed([f"{title}\n{h}\n{t}" for h, t in chunks])
    return store.upsert_document(source, title, text, chunks, vectors)


def ingest_path(store, embedder, path, max_words=220, overlap=40):
    paths = [path] if os.path.isfile(path) else [
        os.path.join(d, f) for d, _, fs in os.walk(path) for f in sorted(fs)]
    counts = {}
    for p in paths:
        title, text = read_file(p)
        if not text:
            continue
        status = _store(store, embedder, os.path.abspath(p), title, text, max_words, overlap)
        counts[status] = counts.get(status, 0) + 1
    return counts


def ingest_site(store, embedder, url, max_pages=50, delay=1.0, max_words=220, overlap=40, prune=False):
    counts, seen = {}, set()
    for page in crawl(url, max_pages=max_pages, delay=delay):
        seen.add(page.url)
        status = _store(store, embedder, page.url, page.title, page.text, max_words, overlap)
        counts[status] = counts.get(status, 0) + 1
        print(f"  {status:<9} {page.url}")
    if prune and seen:
        counts["removed"] = store.delete_missing(seen, prefix=url.rstrip("/"))
    return counts
