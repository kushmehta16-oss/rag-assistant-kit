"""Offline tests: no network, no model downloads, no API calls."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ragkit.chat import NO_CONTEXT, Assistant
from ragkit.chunking import chunk_text
from ragkit.evaluate import evaluate
from ragkit.ingest import ingest_path
from ragkit.retrieve import Retriever, dedupe_by_source, rrf
from ragkit.scrape import html_to_text
from ragkit.store import Chunk, Store

DOC = """# Admissions

## Fees
Tuition fees for home students are 9,250 pounds per year. International students pay 22,000 pounds.

## Deadlines
Applications for September entry close on 30 June. Late applications are reviewed if places remain.

# Accommodation
All first-year students are guaranteed a room in halls if they apply by 1 August.
"""


class FakeEmbedder:
    """Bag-of-words hashing embedder: deterministic, good enough to test the vector path."""

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(64, dtype=np.float32)
            for w in t.lower().split():
                v[hash(w.strip(".,?")) % 64] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        return np.array(out)


@pytest.fixture
def store(tmp_path):
    (tmp_path / "content").mkdir()
    (tmp_path / "content" / "uni.md").write_text(DOC)
    s = Store(str(tmp_path / "t.db"))
    ingest_path(s, FakeEmbedder(), str(tmp_path / "content"), max_words=40, overlap=5)
    return s


def test_chunking_keeps_heading_path_and_bounds():
    chunks = chunk_text(DOC, max_words=40, overlap_words=5)
    headings = [h for h, _ in chunks]
    assert "Admissions > Fees" in headings and "Accommodation" in headings
    assert all(len(t.split()) <= 45 for _, t in chunks)


def test_chunking_overlap_carries_words():
    text = "# A\n\n" + " ".join(f"w{i}." for i in range(100))
    chunks = chunk_text(text, max_words=30, overlap_words=10)
    assert len(chunks) > 1
    assert chunks[1][1].split()[:10] == chunks[0][1].split()[-10:]


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_text(DOC, max_words=10, overlap_words=10)


def test_html_to_text_strips_noise_and_keeps_headings():
    html = """<html><head><title>Fees</title></head><body>
      <nav>Home | About</nav><div class="cookie-banner">Accept cookies</div>
      <main><h2>Tuition</h2><p>Home students pay 9,250.</p><ul><li>Pay in instalments</li></ul></main>
      <footer>Copyright</footer><script>track()</script></body></html>"""
    title, text = html_to_text(html)
    assert title == "Fees"
    assert "## Tuition" in text and "- Pay in instalments" in text
    for noise in ("Home | About", "Accept cookies", "Copyright", "track()"):
        assert noise not in text


def test_hash_text_in_body_is_not_a_heading():
    _, text = html_to_text("<main><h2>Loops</h2><pre># a comment\nfor x in y: pass</pre><p>#1 ranked course</p></main>")
    headings = [h for h, _ in chunk_text(text)]
    assert headings and all(h == "Loops" for h in headings)


def test_reingest_unchanged_is_skipped(store, tmp_path):
    counts = ingest_path(store, FakeEmbedder(), str(tmp_path / "content"), max_words=40, overlap=5)
    assert counts == {"unchanged": 1}


def test_changed_content_replaces_chunks(store, tmp_path):
    before = store.stats()["chunks"]
    (tmp_path / "content" / "uni.md").write_text("# Short\n\nOnly one section now about parking permits.")
    counts = ingest_path(store, FakeEmbedder(), str(tmp_path / "content"))
    assert counts == {"updated": 1}
    assert store.stats()["chunks"] < before
    assert store.bm25("tuition") == []  # old chunks removed from the FTS index too


def test_bm25_finds_exact_terms(store):
    top = store.bm25("international tuition fees", 3)
    assert top and "22,000" in top[0].text


def test_rrf_rewards_agreement():
    a, b, c = (Chunk(i, "s", "t", "", "x") for i in (1, 2, 3))
    fused = rrf([[a, b, c], [b, a]])
    assert [x.id for x in fused][:2] in ([1, 2], [2, 1]) and fused[-1].id == 3


def test_dedupe_by_source_caps_one_page():
    chunks = [Chunk(i, "same" if i < 4 else "other", "t", "", "x") for i in range(6)]
    assert [c.source for c in dedupe_by_source(chunks, 2)] == ["same", "same", "other", "other"]


def test_hybrid_retriever_and_eval(store, tmp_path):
    r = Retriever(store, embedder=FakeEmbedder())
    top = r.search("when do applications close", top_k=3)
    assert any("30 June" in c.text for c in top)
    golden = tmp_path / "golden.jsonl"
    golden.write_text("\n".join(json.dumps(x) for x in [
        {"question": "When do applications close?", "expected": "30 June", "match": "text"},
        {"question": "Is accommodation guaranteed?", "expected": "guaranteed", "match": "text"},
    ]))
    res = evaluate(r, str(golden), k=3)
    assert res["hit@3"] == 1.0 and 0 < res["mrr"] <= 1


# ---- chat, with a fake Anthropic client --------------------------------------
class FakeStream:
    def __init__(self, final):
        self.final = final
        self.text_stream = iter([b.text for b in final.content if b.type == "text"])

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.final


class FakeClient:
    def __init__(self):
        self.calls = []
        cit = SimpleNamespace(document_title="Admissions | Admissions > Deadlines",
                              cited_text="Applications for September entry close on 30 June.")
        final = SimpleNamespace(model="claude-opus-5-6", stop_reason="end_turn", content=[
            SimpleNamespace(type="text", text="Applications close on 30 June.", citations=[cit])])
        api = SimpleNamespace(stream=lambda **kw: (self.calls.append(kw), FakeStream(final))[1],
                              create=lambda **kw: (self.calls.append(kw), SimpleNamespace(
                                  content=[SimpleNamespace(type="text", text="September entry deadline")]))[1])
        self.messages = api
        self.beta = SimpleNamespace(messages=api)


def test_assistant_grounds_and_cites(store):
    client = FakeClient()
    bot = Assistant(Retriever(store, embedder=FakeEmbedder()), client=client)
    out = []
    ans = bot.ask("When do applications close?", stream_to=out.append)
    req = client.calls[-1]
    docs = [b for b in req["messages"][0]["content"] if b["type"] == "document"]
    assert docs and all(d["citations"] == {"enabled": True} for d in docs)
    assert req["model"] == "claude-opus-5-6" and req["fallbacks"] == "default"
    assert "".join(out) == ans.text and ans.streamed
    assert ans.sources and ans.sources[0][2].startswith("Applications")
    # follow-up: history is append-only and the query is condensed first
    bot.ask("and is that the same for late applicants?")
    assert client.calls[-2]["system"].startswith("Rewrite")
    assert [m["role"] for m in bot.messages] == ["user", "assistant", "user", "assistant"]


def test_assistant_short_circuits_without_context(tmp_path):
    bot = Assistant(Retriever(Store(str(tmp_path / "empty.db"))), client=FakeClient())
    ans = bot.ask("anything?")
    assert ans.text == NO_CONTEXT and not ans.streamed and bot.client.calls == []
