"""Content storage: one SQLite file holds documents, chunks, embeddings and a BM25 index.

Tables
  documents  one row per source (web page or file), with a content hash for change detection
  chunks     the retrievable units, with heading context and an optional embedding
  chunks_fts FTS5 index over chunk text, used for BM25 keyword search
"""
import hashlib
import sqlite3
import time
from dataclasses import dataclass

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY,
  source TEXT UNIQUE NOT NULL,
  title TEXT,
  content_hash TEXT NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL,
  heading TEXT,
  text TEXT NOT NULL,
  embedding BLOB
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, heading, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text, heading) VALUES (new.id, new.text, new.heading);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text, heading) VALUES ('delete', old.id, old.text, old.heading);
END;
"""


@dataclass
class Chunk:
    id: int
    source: str
    title: str
    heading: str
    text: str
    score: float = 0.0


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, path: str = "ragkit.db"):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    # ---- writes -------------------------------------------------------------
    def upsert_document(self, source, title, text, chunks, embeddings=None) -> str:
        """Store a document and its chunks. Returns 'added', 'updated' or 'unchanged'.

        Unchanged content (same hash) is skipped, so re-scraping a site is cheap.
        """
        h = content_hash(text)
        row = self.db.execute("SELECT id, content_hash FROM documents WHERE source=?", (source,)).fetchone()
        if row and row[1] == h:
            return "unchanged"
        with self.db:
            if row:
                self.db.execute("DELETE FROM chunks WHERE doc_id=?", (row[0],))
                self.db.execute("UPDATE documents SET title=?, content_hash=?, updated_at=? WHERE id=?",
                                (title, h, time.time(), row[0]))
                doc_id, status = row[0], "updated"
            else:
                cur = self.db.execute(
                    "INSERT INTO documents(source, title, content_hash, updated_at) VALUES (?,?,?,?)",
                    (source, title, h, time.time()))
                doc_id, status = cur.lastrowid, "added"
            for i, (heading, chunk_text) in enumerate(chunks):
                emb = None
                if embeddings is not None:
                    emb = np.asarray(embeddings[i], dtype=np.float32).tobytes()
                self.db.execute("INSERT INTO chunks(doc_id, ord, heading, text, embedding) VALUES (?,?,?,?,?)",
                                (doc_id, i, heading, chunk_text, emb))
        return status

    def delete_missing(self, keep_sources, prefix: str) -> int:
        """Remove documents under `prefix` that are no longer present (e.g. deleted web pages)."""
        rows = self.db.execute("SELECT id, source FROM documents WHERE source LIKE ?", (prefix + "%",)).fetchall()
        gone = [r[0] for r in rows if r[1] not in keep_sources]
        with self.db:
            for doc_id in gone:
                self.db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
                self.db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        return len(gone)

    # ---- reads --------------------------------------------------------------
    def _rows_to_chunks(self, rows, scores):
        return [Chunk(id=r[0], source=r[1], title=r[2] or "", heading=r[3] or "", text=r[4], score=s)
                for r, s in zip(rows, scores)]

    def get_chunks(self, ids):
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        rows = self.db.execute(
            f"SELECT c.id, d.source, d.title, c.heading, c.text FROM chunks c JOIN documents d ON d.id=c.doc_id "
            f"WHERE c.id IN ({q})", list(ids)).fetchall()
        by_id = {r[0]: r for r in rows}
        return self._rows_to_chunks([by_id[i] for i in ids if i in by_id], [0.0] * len(ids))

    def bm25(self, query: str, k: int = 20):
        """Keyword search. FTS5's bm25() is lower-is-better, so the sign is flipped."""
        terms = [t for t in "".join(ch if ch.isalnum() else " " for ch in query.lower()).split() if len(t) > 1]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self.db.execute(
            "SELECT c.id, d.source, d.title, c.heading, c.text, bm25(chunks_fts) AS s "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid JOIN documents d ON d.id = c.doc_id "
            "WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?", (match, k)).fetchall()
        return self._rows_to_chunks([r[:5] for r in rows], [-r[5] for r in rows])

    def vector_search(self, query_vec, k: int = 20):
        """Brute-force cosine similarity. Fine up to ~100k chunks; swap for an ANN index beyond that."""
        rows = self.db.execute(
            "SELECT c.id, d.source, d.title, c.heading, c.text, c.embedding FROM chunks c "
            "JOIN documents d ON d.id=c.doc_id WHERE c.embedding IS NOT NULL").fetchall()
        if not rows:
            return []
        mat = np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rows])
        q = np.asarray(query_vec, dtype=np.float32)
        sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-9)
        top = np.argsort(-sims)[:k]
        return self._rows_to_chunks([rows[i][:5] for i in top], [float(sims[i]) for i in top])

    def stats(self):
        d = self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        c = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        e = self.db.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
        return {"documents": d, "chunks": c, "embedded_chunks": e}
