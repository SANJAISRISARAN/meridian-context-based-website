import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag.index import HybridIndex
from rag.ingest import make_document, chunk_document, read_file, IngestError
from rag.sample import SAMPLE_NAME, SAMPLE_TEXT
from rag.text import tokenize
import pytest


def build(size=900, overlap=150):
    doc = make_document(SAMPLE_NAME, "md", [(None, SAMPLE_TEXT)])
    idx = HybridIndex()
    idx.add(chunk_document(doc, idx.next_cid(), size, overlap))
    return idx


def test_chunking_respects_size_and_keeps_sections():
    doc = make_document("a.md", "md", [(None, SAMPLE_TEXT)])
    chunks = chunk_document(doc, 0, 700, 120)
    assert len(chunks) > 5
    assert all(len(c.text) <= 700 + 20 for c in chunks)
    assert {c.section for c in chunks} >= {"Chunking", "Evaluation", "Grounded prompting"}


def test_overlap_repeats_text():
    doc = make_document("a.txt", "txt", [(None, ". ".join(f"Sentence number {i} about topic {i}" for i in range(80)) + ".")])
    chunks = chunk_document(doc, 0, 300, 100)
    assert len(chunks) > 3
    assert any(chunks[i].text.split(". ")[-1][:20] in chunks[i + 1].text for i in range(len(chunks) - 1))


def test_pages_not_crossed():
    doc = make_document("p.pdf", "pdf", [(1, "Alpha beta gamma. " * 40), (2, "Delta epsilon zeta. " * 40)])
    chunks = chunk_document(doc, 0, 400, 50)
    assert {c.page for c in chunks} == {1, 2}
    assert all(("Alpha" in c.text) == (c.page == 1) for c in chunks)


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "tfidf"])
def test_retrieval_finds_right_section(mode):
    idx = build()
    hits = idx.search("What does reciprocal rank fusion do?", k=3, mode=mode)
    assert hits and hits[0].chunk.section == "Hybrid retrieval and rank fusion"


def test_hybrid_has_component_ranks():
    hits = build().search("chunk size and overlap", k=3)
    assert set(hits[0].ranks) <= {"bm25", "tfidf"} and hits[0].scores["bm25"] > 0


def test_no_match_returns_empty():
    assert build().search("quantum chromodynamics lagrangian", k=3) == []


def test_mmr_changes_selection_and_returns_k():
    idx = build(size=400, overlap=100)
    plain = idx.search("retrieval passages", k=5, diversity=0.0)
    diverse = idx.search("retrieval passages", k=5, diversity=0.8)
    assert len(plain) == len(diverse) == 5
    assert [h.chunk.cid for h in plain] != [h.chunk.cid for h in diverse]


def test_remove_document_rebuilds():
    idx = build()
    doc_id = idx.chunks[0].doc_id
    idx.remove_document(doc_id)
    assert idx.search("retrieval", k=3) == []


def test_dense_ranker_is_fused_when_embedder_present():
    import numpy as np
    vocab = ["chunk", "retrieval", "fusion", "prompt"]
    def embed(texts):
        m = np.array([[t.lower().count(w) for w in vocab] for t in texts], dtype=np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True); n[n == 0] = 1
        return m / n
    idx = build(); idx.set_embedder(embed)
    hits = idx.search("fusion of retrieval lists", k=3)
    assert any("semantic" in h.ranks for h in hits)
    assert idx.max_fused("hybrid") > HybridIndex().max_fused("hybrid")


def test_readers():
    assert read_file("n.txt", b"hello world. second sentence.").characters > 10
    d = read_file("t.csv", b"name,role\nAda,Engineer\nGrace,Admiral\n")
    assert "name: Ada; role: Engineer" in d.segments[0][1]
    with pytest.raises(IngestError):
        read_file("x.exe", b"zz")
    with pytest.raises(IngestError):
        read_file("e.txt", b"   ")


def test_tokenizer_consistency():
    assert tokenize("Chunks chunking chunked") == ["chunk"] * 3
    assert tokenize("The cache and caches") == ["cach", "cach"]
