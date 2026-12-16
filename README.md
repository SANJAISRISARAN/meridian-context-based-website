# Meridian

A retrieval-augmented question answering workspace built with Streamlit and Groq. It upgrades the original
notebook chatbot (a plain Groq chat loop with no knowledge source) into a document-grounded system: answers
are built only from retrieved passages, every claim carries a numbered citation, and the evidence is shown
beside the answer.

## Run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Provide the Groq key in any one of these ways: paste it in the sidebar, export `GROQ_API_KEY`, or add it to
`.streamlit/secrets.toml` as `GROQ_API_KEY = "..."`. Models are discovered from the account at connect time,
using the same filtering the notebook used, with preferred models listed first.

## What changed from the notebook

| Notebook | Meridian |
| --- | --- |
| No documents, model answers from training data | PDF, Word, Markdown, text and CSV ingestion |
| Whole conversation sent as-is | Sentence-aware chunking with overlap, page and section metadata |
| No retrieval | Hybrid retrieval: BM25 and TF-IDF fused with reciprocal rank fusion, optional dense vectors |
| Redundant context | Maximal marginal relevance to remove near-duplicate passages |
| Follow-ups lose their subject | Follow-up questions rewritten into standalone search queries |
| Free-form answers | Grounded prompt, inline citations, refusal when evidence is missing |
| Terminal loop | Streaming answers, evidence panel, retrieval inspector, session statistics, export |

## Interface

- **Ask**: conversation on the left, evidence on the right. Retrieved passages show matched terms highlighted,
  a relevance bar, per-ranker ranks, and a "Cited" mark for passages the answer used. Enable "Show related web
  images" in the sidebar to search the user's question and add downloadable image results to each answer. "Show
  evidence" on any earlier answer reloads its sources.
- **Information**: a separate written-answer query section with document citations and no image search.
- **Library**: document table, passage browser, pasted text, webpage URLs, and re-indexing after changing chunk settings.
- **Inspector**: run retrieval on its own (no API key needed) and compare BM25, TF-IDF and semantic scores;
  view the trace of the last answered question, including any rewritten query.
- **Images**: search Wikimedia Commons, inspect the source page and licence, prepare an original image, and
  download it to the computer running the browser.
- **Session**: latency and citation statistics, plus Markdown and JSON export.

## Layout

    app.py            interface and orchestration
    ui.py             stylesheet loading, header, evidence cards (all dynamic text is HTML-escaped)
    assets/style.css  visual design
    rag/ingest.py     readers and chunker
    rag/index.py      BM25, TF-IDF, optional dense vectors, RRF fusion, MMR
    rag/llm.py        model discovery, query rewriting, grounded prompt, streaming
    rag/text.py       tokeniser and light stemmer
    tests/            engine tests and a headless end-to-end app test (Groq mocked)

Run the tests with `pytest tests -q`.

## Notes

- The library lives in the browser session. A refresh clears it, and nothing is written to disk.
- Web-image downloads are initiated by the browser via Streamlit's download control; they are not retained by the app.
- Public webpages can be added from the Library view by URL. Pages are converted to readable text and indexed like uploaded documents.
- Image results come from Wikimedia Commons. Always check the individual source page for the current licence and
  attribution requirements before publishing an image.
- Scanned PDFs have no text layer and are rejected with a clear message; run OCR first.
- To enable semantic retrieval, install `sentence-transformers` and tick "Add semantic vectors" in the sidebar.
