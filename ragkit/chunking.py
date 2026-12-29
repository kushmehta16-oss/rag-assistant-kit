"""Chunking: split documents into retrievable units that keep their heading context.

Strategy (structure-aware, then size-bounded):
  1. Split on markdown-style headings so a chunk never straddles two sections.
  2. Within a section, pack paragraphs up to `max_words`; split oversized paragraphs on sentences.
  3. Carry `overlap_words` from the end of one chunk into the next so answers that span a
     boundary are still retrievable.
Each chunk is returned as (heading_path, text). The heading path ("Admissions > Fees") is stored
with the chunk and prepended at embed time, which helps short chunks match the right query.
"""
import re

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _sections(text):
    path, buf, out = [], [], []
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            if buf:
                out.append((" > ".join(path), "\n".join(buf).strip()))
                buf = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2)]
        else:
            buf.append(line)
    if buf:
        out.append((" > ".join(path), "\n".join(buf).strip()))
    return [(h, t) for h, t in out if t]


def _units(section_text, max_words):
    """Paragraphs, with any paragraph longer than max_words split into sentence groups."""
    for para in re.split(r"\n\s*\n", section_text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para.split()) <= max_words:
            yield para
            continue
        cur = []
        for sent in SENTENCE.split(para):
            if cur and len(" ".join(cur + [sent]).split()) > max_words:
                yield " ".join(cur)
                cur = []
            cur.append(sent)
        if cur:
            yield " ".join(cur)


def chunk_text(text: str, max_words: int = 220, overlap_words: int = 40):
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    chunks = []
    for heading, body in _sections(text):
        cur = []
        for unit in _units(body, max_words):
            words = unit.split()
            if cur and len(cur) + len(words) > max_words:
                chunks.append((heading, " ".join(cur)))
                cur = cur[-overlap_words:] if overlap_words else []
            cur.extend(words)
        if cur:
            chunks.append((heading, " ".join(cur)))
    return chunks
