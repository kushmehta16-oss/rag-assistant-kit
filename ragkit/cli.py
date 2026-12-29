"""Command line: ragkit scrape | ingest | search | chat | eval | stats"""
import argparse
import json
import sys

from .store import Store


def _retriever(args, rerank=False):
    from .retrieve import Retriever, try_embedder
    embedder = None if args.no_embeddings else try_embedder()
    reranker = None
    if rerank:
        from .retrieve import Reranker
        reranker = Reranker()
    return Retriever(Store(args.db), embedder=embedder, reranker=reranker), embedder


def main(argv=None):
    p = argparse.ArgumentParser(prog="ragkit", description="RAG toolkit for conversational assistants")
    p.add_argument("--db", default="ragkit.db", help="SQLite store (default ragkit.db)")
    p.add_argument("--no-embeddings", action="store_true", help="BM25 only, skip local embeddings")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scrape", help="crawl a website into the store")
    s.add_argument("url"); s.add_argument("--max-pages", type=int, default=50)
    s.add_argument("--delay", type=float, default=1.0); s.add_argument("--prune", action="store_true",
                   help="remove stored pages under this URL that were not found this time")
    s = sub.add_parser("ingest", help="add local files (md, txt, html, pdf)"); s.add_argument("path")
    s = sub.add_parser("search", help="show retrieved chunks for a query")
    s.add_argument("query"); s.add_argument("-k", type=int, default=6); s.add_argument("--rerank", action="store_true")
    s = sub.add_parser("chat", help="chat with the assistant")
    s.add_argument("--rerank", action="store_true"); s.add_argument("-k", type=int, default=6)
    s.add_argument("--no-fallbacks", action="store_true", help="skip the server-side refusal fallback beta")
    s = sub.add_parser("eval", help="score retrieval on a golden JSONL set")
    s.add_argument("golden"); s.add_argument("-k", type=int, default=6); s.add_argument("--rerank", action="store_true")
    sub.add_parser("stats", help="show store size")
    args = p.parse_args(argv)

    if args.cmd == "stats":
        print(json.dumps(Store(args.db).stats(), indent=2)); return
    if args.cmd in ("scrape", "ingest"):
        from .ingest import ingest_path, ingest_site
        from .retrieve import try_embedder
        embedder = None if args.no_embeddings else try_embedder()
        if embedder is None and not args.no_embeddings:
            print("note: sentence-transformers not installed, storing for BM25 only", file=sys.stderr)
        store = Store(args.db)
        counts = (ingest_site(store, embedder, args.url, args.max_pages, args.delay, prune=args.prune)
                  if args.cmd == "scrape" else ingest_path(store, embedder, args.path))
        print(json.dumps({"result": counts, **store.stats()})); return

    retriever, _ = _retriever(args, rerank=getattr(args, "rerank", False))
    if args.cmd == "search":
        for i, c in enumerate(retriever.search(args.query, top_k=args.k), 1):
            print(f"[{i}] {c.score:.4f}  {c.title} | {c.heading}\n    {c.source}\n    {c.text[:240]}...\n")
    elif args.cmd == "eval":
        from .evaluate import evaluate
        print(json.dumps(evaluate(retriever, args.golden, k=args.k), indent=2))
    elif args.cmd == "chat":
        from .chat import Assistant
        bot = Assistant(retriever, top_k=args.k, use_fallbacks=not args.no_fallbacks)
        print("Ask a question (Ctrl-D to quit).")
        while True:
            try:
                q = input("\nyou> ").strip()
            except EOFError:
                break
            if not q:
                continue
            print("bot> ", end="", flush=True)
            ans = bot.ask(q, stream_to=lambda t: print(t, end="", flush=True))
            if not ans.streamed:
                print(ans.text, end="")
            print()
            for title, src, _ in ans.sources:
                print(f"   source: {title} ({src})")


if __name__ == "__main__":
    main()
