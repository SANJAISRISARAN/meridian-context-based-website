"""Meridian: a retrieval-augmented question answering workspace built on Streamlit and Groq."""
from __future__ import annotations

import importlib.util
import json
import os
import time
from datetime import datetime

import pandas as pd
import streamlit as st

import ui
import image_search
import web_ingest
from rag import llm
from rag.index import MODES, HybridIndex
from rag.ingest import SUPPORTED_TYPES, IngestError, chunk_document, make_document, read_file
from rag.sample import SAMPLE_NAME, SAMPLE_TEXT, STARTER_QUESTIONS
from rag.text import tokenize

st.set_page_config(page_title="Meridian", page_icon=":material/menu_book:", layout="wide", initial_sidebar_state="expanded")

VIEWS = ["Ask", "Information", "Library", "Images", "Inspector", "Session"]
USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/auto_stories:"
NO_MATCH = (
    "No passage in the library matches this question, so no answer was generated. "
    "Try different wording, add a relevant document, or raise the number of passages in Retrieval settings."
)


# --------------------------------------------------------------------------- state
def init_state() -> None:
    ss = st.session_state
    defaults = {
        "index": HybridIndex(),
        "docs": [],
        "messages": [],
        "client": None,
        "models": [],
        "connect_error": "",
        "processed_files": set(),
        "ingest_log": [],
        "selected": None,
        "probe": None,
        "view": "Ask",
        "uploader_nonce": 0,
        "auto_tried": False,
        "queued": None,
        "image_results": [],
        "image_query": "",
        "image_downloads": {},
        "show_images": False,
        "info_result": None,
    }
    for key, value in defaults.items():
        ss.setdefault(key, value)


def stored_key() -> str:
    try:
        value = st.secrets.get("GROQ_API_KEY")
        if value:
            return str(value)
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


def connect(key: str) -> None:
    ss = st.session_state
    key = (key or "").strip()
    if not key:
        ss.connect_error = "Enter a Groq API key to connect."
        return
    try:
        client = llm.make_client(key)
        models = llm.list_models(client)
    except Exception as exc:
        ss.client, ss.models = None, []
        ss.connect_error = llm.friendly_error(exc)
        return
    ss.client, ss.models, ss.connect_error = client, models, ""
    ss["model"] = models[0]


def disconnect() -> None:
    ss = st.session_state
    ss.client, ss.models = None, []
    ss.pop("model", None)
    ss.pop("key_input", None)


# --------------------------------------------------------------------------- documents
def ingest_document(doc) -> None:
    ss = st.session_state
    chunks = chunk_document(doc, ss.index.next_cid(), ss.get("chunk_size", 900), ss.get("overlap", 150))
    doc.chunks = len(chunks)
    ss.index.add(chunks)
    ss.docs.append(doc)


def add_sample() -> None:
    if any(d.name == SAMPLE_NAME for d in st.session_state.docs):
        return
    ingest_document(make_document(SAMPLE_NAME, "md", [(None, SAMPLE_TEXT)]))


def remove_document(doc_id: str) -> None:
    ss = st.session_state
    ss.index.remove_document(doc_id)
    ss.docs = [d for d in ss.docs if d.doc_id != doc_id]


def remove_all() -> None:
    ss = st.session_state
    ss.index.clear()
    ss.docs = []


def reindex_all() -> None:
    ss = st.session_state
    docs = list(ss.docs)
    ss.index.clear()
    ss.docs = []
    for doc in docs:
        ingest_document(doc)


def process_uploads(files) -> None:
    ss = st.session_state
    log = []
    for f in files or []:
        if f.file_id in ss.processed_files:
            continue
        ss.processed_files.add(f.file_id)
        try:
            doc = read_file(f.name, f.getvalue())
            if any(d.name == doc.name and d.characters == doc.characters for d in ss.docs):
                log.append(("info", f"{f.name} is already in the library."))
                continue
            ingest_document(doc)
            log.append(("ok", f"{f.name}: {doc.chunks} passages indexed."))
        except IngestError as exc:
            log.append(("error", f"{f.name}: {exc}"))
    if log:
        ss.ingest_log = log


def queue_question(question: str) -> None:
    st.session_state.queued = question


def go_to(view: str) -> None:
    st.session_state.view = view


def select_message(i: int) -> None:
    st.session_state.selected = i


def clear_conversation() -> None:
    st.session_state.messages = []
    st.session_state.selected = None


@st.cache_resource(show_spinner="Loading the embedding model. This happens once per session.")
def load_embedder():
    return llm.sentence_transformer_embedder()


# --------------------------------------------------------------------------- sidebar
def sidebar() -> dict:
    ss = st.session_state
    if not ss.client and not ss.auto_tried and stored_key():
        ss.auto_tried = True
        connect(stored_key())

    with st.sidebar:
        st.markdown('<div class="side-brand">Meridian</div><div class="side-note">Retrieval workspace</div>', unsafe_allow_html=True)

        ui.sidebar_heading("Connection")
        if ss.client:
            st.selectbox("Model", ss.models, key="model", help="Models available to this API key, best candidates first.")
            st.button("Disconnect", on_click=disconnect, width="stretch")
        else:
            if not stored_key():
                st.text_input("Groq API key", type="password", key="key_input", placeholder="Paste key to connect")
            st.button(
                "Connect to Groq",
                type="primary",
                width="stretch",
                on_click=lambda: connect(stored_key() or ss.get("key_input", "")),
            )
            if ss.connect_error:
                st.error(ss.connect_error)

        ui.sidebar_heading("Documents")
        files = st.file_uploader(
            "Add documents",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            key=f"uploader_{ss.uploader_nonce}",
            help="PDF, Word, Markdown, plain text, or CSV. Files stay in this browser session only.",
        )
        process_uploads(files)
        for kind, text in ss.ingest_log:
            {"ok": st.success, "error": st.error, "info": st.info}[kind](text)
        with st.expander("Ingestion settings"):
            st.slider("Passage size (characters)", 300, 2000, 900, 50, key="chunk_size")
            st.slider("Overlap (characters)", 0, 400, 150, 25, key="overlap")
            st.caption("Applies to documents added afterwards. Use Re-index in the Library view for existing ones.")

        ui.sidebar_heading("Retrieval")
        has_st = importlib.util.find_spec("sentence_transformers") is not None
        use_semantic = False
        if has_st:
            use_semantic = st.checkbox(
                "Add semantic vectors",
                key="use_semantic",
                help="Adds a dense-vector ranker to the hybrid fusion. Downloads a small embedding model on first use.",
            )
        embedder = None
        if use_semantic:
            try:
                embedder = load_embedder()
            except Exception as exc:
                st.error(f"The embedding model could not be loaded ({exc.__class__.__name__}).")
        ss.index.set_embedder(embedder)

        options = [m for m in MODES if m != "semantic" or embedder is not None]
        if ss.get("mode") not in options:
            ss["mode"] = "hybrid"
        st.selectbox("Method", options, format_func=MODES.get, key="mode")
        st.slider("Passages to retrieve", 1, 10, 5, key="top_k")
        st.slider("Diversity", 0.0, 1.0, 0.2, 0.05, key="diversity", help="Higher values reduce near-duplicate passages (maximal marginal relevance).")
        st.toggle("Rewrite follow-up questions", value=True, key="rewrite", help="Resolves references such as 'it' or 'that' using the conversation before searching.")
        st.toggle("Show related web images", key="show_images", help="Searches Wikimedia Commons using each question and shows downloadable related images.")

        ui.sidebar_heading("Generation")
        st.selectbox("Answer style", list(llm.STYLES), index=1, key="style")
        st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temperature")
        st.slider("Maximum answer length (tokens)", 256, 4096, 1024, 128, key="max_tokens")

        ui.sidebar_heading("Conversation")
        st.button("Clear conversation", on_click=clear_conversation, width="stretch", disabled=not ss.messages)

    return {
        "mode": ss["mode"],
        "k": ss["top_k"],
        "diversity": ss["diversity"],
        "rewrite": ss["rewrite"],
        "style": ss["style"],
        "temperature": ss["temperature"],
        "max_tokens": ss["max_tokens"],
        "show_images": ss["show_images"],
    }


# --------------------------------------------------------------------------- helpers
def hit_to_dict(hit) -> dict:
    c = hit.chunk
    return {
        "source": c.source,
        "page": c.page,
        "section": c.section,
        "text": c.text,
        "score": hit.score,
        "ranks": dict(hit.ranks),
        "scores": dict(hit.scores),
        "cited": False,
    }


def trace_summary(trace: dict) -> str:
    parts = [f"{trace.get('passages', 0)} passages", f"retrieval {trace.get('retrieval_ms', 0):.0f} ms"]
    if trace.get("first_token_s") is not None:
        parts.append(f"first token {trace['first_token_s']:.1f} s")
    if trace.get("total_s") is not None:
        parts.append(f"total {trace['total_s']:.1f} s")
    if trace.get("model"):
        parts.append(trace["model"])
    return ", ".join(parts)


def render_evidence(slot, message: dict | None, mode: str, label: str) -> None:
    with slot.container():
        if not message:
            ui.evidence_panel([], set(), 1.0, label or "Select an answer to review its sources.")
            return
        trace = message.get("trace", {})
        max_fused = st.session_state.index.max_fused(trace.get("mode", mode))
        ui.evidence_panel(message["evidence"], set(trace.get("terms", [])), max_fused, label)


def conversation_markdown() -> str:
    lines = [f"# Meridian conversation", f"Exported {datetime.now():%Y-%m-%d %H:%M}", ""]
    for m in st.session_state.messages:
        if m["role"] == "user":
            lines += [f"## Question", m["content"], ""]
        else:
            lines += ["### Answer", m["content"], ""]
            if m.get("evidence"):
                lines.append("Sources")
                for i, e in enumerate(m["evidence"], 1):
                    page = f", page {e['page']}" if e.get("page") else ""
                    mark = " (cited)" if e.get("cited") else ""
                    lines.append(f"{i}. {e['source']}{page}{mark}")
                lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the ask view
def render_onboarding() -> None:
    ss = st.session_state
    st.markdown("#### Set up your workspace")
    ui.onboarding(
        [
            (bool(ss.client), "Connect to Groq", "Add your API key in the sidebar. Models are discovered from your account."),
            (bool(ss.docs), "Add a document", "Upload PDF, Word, Markdown, text, or CSV files, or load the built-in sample."),
            (bool(ss.messages), "Ask a question", "Answers cite numbered passages, and the evidence appears beside them."),
        ]
    )
    if not ss.docs:
        st.button("Load the sample document", on_click=add_sample, type="primary")
    st.caption("Retrieval can be tested without a key in the Inspector view.")
    st.button("Open Inspector", on_click=go_to, args=("Inspector",), type="tertiary")


def render_starters() -> None:
    ss = st.session_state
    st.markdown("#### Ready for questions")
    st.caption("Start with a suggestion or type your own below.")
    questions = STARTER_QUESTIONS if any(d.name == SAMPLE_NAME for d in ss.docs) else [
        "Summarise the main points of these documents.",
        "List the key terms and their definitions.",
        "What decisions or recommendations are stated?",
    ]
    for q in questions:
        st.button(q, key=f"starter_{q}", on_click=queue_question, args=(q,), width="stretch")


def run_turn(question: str, settings: dict, evidence_slot) -> None:
    ss = st.session_state
    history = [m for m in ss.messages if not m.get("error")]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        trace = {"mode": settings["mode"], "k": settings["k"], "diversity": settings["diversity"], "model": ss.get("model")}
        with st.status("Retrieving evidence", expanded=False) as status:
            search_query = question
            if settings["rewrite"] and history:
                status.update(label="Interpreting the question in context")
                search_query = llm.rewrite_query(ss.client, ss["model"], question, history)
            started = time.perf_counter()
            hits = ss.index.search(search_query, settings["k"], settings["mode"], settings["diversity"])
            trace["retrieval_ms"] = (time.perf_counter() - started) * 1000
            trace.update(
                search_query=search_query,
                original_query=question,
                passages=len(hits),
                terms=sorted(set(tokenize(search_query))),
            )
            status.update(
                label=f"Retrieved {len(hits)} passages in {trace['retrieval_ms']:.0f} ms", state="complete"
            )

        evidence = [hit_to_dict(h) for h in hits]
        message = {"role": "assistant", "content": "", "evidence": evidence, "trace": trace, "images": []}
        render_evidence(evidence_slot, message, settings["mode"], "Retrieved for the current question")

        if not hits:
            answer = NO_MATCH
            st.markdown(answer)
        else:
            messages = llm.build_messages(question, hits, history, settings["style"])
            meta: dict = {}
            placeholder, answer = st.empty(), ""
            try:
                for delta in llm.stream_answer(
                    ss.client, ss["model"], messages, settings["temperature"], settings["max_tokens"], meta
                ):
                    answer += delta
                    placeholder.markdown(llm.badge_citations(answer) + " |")
            except Exception as exc:
                message["error"] = True
                st.error(llm.friendly_error(exc))
                if not answer:
                    answer = "The request could not be completed."
            placeholder.markdown(llm.badge_citations(answer))
            if meta.get("finish_reason") == "length":
                st.caption("The answer reached the length limit. Raise the maximum answer length in the sidebar for more.")
            trace.update({k: meta.get(k) for k in ("first_token_s", "total_s", "prompt_tokens", "completion_tokens", "finish_reason")})
            st.caption(trace_summary(trace))

        if settings["show_images"]:
            with st.status("Finding related images", expanded=False) as image_status:
                try:
                    message["images"] = cached_image_search(question, 6)
                    image_status.update(label=f"Found {len(message['images'])} related images", state="complete")
                except image_search.ImageSearchError:
                    image_status.update(label="Related image search unavailable", state="error")
            related_images_for_message(message)

        cited = llm.cited_numbers(answer)
        for n, ev in enumerate(evidence, 1):
            ev["cited"] = n in cited
        message["content"] = answer
        ss.messages.append(message)
        ss.selected = len(ss.messages) - 1

    render_evidence(evidence_slot, message, settings["mode"], "Passages marked Cited were used in the answer")


def view_ask(settings: dict) -> None:
    ss = st.session_state
    ready = bool(ss.client and ss.index.chunks)
    placeholder = (
        "Ask a question about your documents"
        if ready
        else "Connect to Groq and add a document to begin"
    )
    typed = st.chat_input(placeholder, disabled=not ready)
    prompt = typed or ss.pop("queued", None)
    ss.queued = None

    chat_col, evidence_col = st.columns([3, 2], gap="large")
    evidence_slot = evidence_col.empty()

    with chat_col:
        last_assistant = max((i for i, m in enumerate(ss.messages) if m["role"] == "assistant"), default=None)
        if ss.selected is None or ss.selected >= len(ss.messages):
            ss.selected = last_assistant
        if not ss.messages and not prompt:
            if ready:
                render_starters()
            else:
                render_onboarding()
        for i, m in enumerate(ss.messages):
            if m["role"] == "user":
                with st.chat_message("user", avatar=USER_AVATAR):
                    st.markdown(m["content"])
            else:
                with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                    st.markdown(llm.badge_citations(m["content"]))
                    related_images_for_message(m)
                    if m.get("trace"):
                        st.caption(trace_summary(m["trace"]))
                    if i != ss.selected and m.get("evidence"):
                        st.button("Show evidence", key=f"show_{i}", on_click=select_message, args=(i,), type="tertiary")
        if prompt and ready:
            render_evidence(evidence_slot, None, settings["mode"], "Searching the library")
            run_turn(prompt, settings, evidence_slot)

    if not (prompt and ready):
        selected = ss.messages[ss.selected] if ss.selected is not None else None
        subtitle = "Passages marked Cited were used in the answer" if selected else ""
        render_evidence(evidence_slot, selected, settings["mode"], subtitle)


# --------------------------------------------------------------------------- information-only view
def view_information(settings: dict) -> None:
    ss = st.session_state
    st.markdown("#### Information query")
    st.caption("Ask about your indexed documents. This section returns written information and sources only; it does not search for images.")
    if not ss.client:
        st.info("Connect to Groq in the sidebar to generate an answer.")
    elif not ss.index.chunks:
        st.info("Add a document or webpage in the Library view before asking a question.")

    with st.form("information_query_form"):
        question = st.text_area("Your query", placeholder="What are the main findings?", height=100, disabled=not (ss.client and ss.index.chunks))
        submitted = st.form_submit_button("Get information", type="primary", disabled=not (ss.client and ss.index.chunks))

    if submitted and question.strip():
        with st.spinner("Searching your documents..."):
            started = time.perf_counter()
            hits = ss.index.search(question.strip(), settings["k"], settings["mode"], settings["diversity"])
            retrieval_ms = (time.perf_counter() - started) * 1000
        evidence = [hit_to_dict(h) for h in hits]
        result = {"role": "assistant", "content": "", "evidence": evidence, "trace": {"mode": settings["mode"], "k": settings["k"], "diversity": settings["diversity"], "retrieval_ms": retrieval_ms, "original_query": question.strip(), "search_query": question.strip(), "passages": len(hits), "terms": sorted(set(tokenize(question.strip())))}}
        if not hits:
            result["content"] = NO_MATCH
        else:
            messages = llm.build_messages(question.strip(), hits, [], settings["style"])
            meta: dict = {}
            answer = ""
            placeholder = st.empty()
            try:
                for delta in llm.stream_answer(ss.client, ss["model"], messages, settings["temperature"], settings["max_tokens"], meta):
                    answer += delta
                    placeholder.markdown(llm.badge_citations(answer) + " |")
            except Exception as exc:
                st.error(llm.friendly_error(exc))
                answer = answer or "The request could not be completed."
            result["content"] = answer
            result["trace"].update({k: meta.get(k) for k in ("first_token_s", "total_s", "completion_tokens", "finish_reason")})
            cited = llm.cited_numbers(answer)
            for n, item in enumerate(evidence, 1):
                item["cited"] = n in cited
            placeholder.markdown(llm.badge_citations(answer))
        ss.info_result = result
        st.rerun()

    result = ss.get("info_result")
    if result:
        st.markdown(llm.badge_citations(result["content"]))
        if result.get("trace", {}).get("retrieval_ms") is not None:
            st.caption(trace_summary(result["trace"]))
        render_evidence(st.empty(), result, settings["mode"], "Sources for this information query")


# --------------------------------------------------------------------------- library view
def view_library() -> None:
    ss = st.session_state
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", len(ss.docs))
    c2.metric("Passages", len(ss.index.chunks))
    c3.metric("Characters", f"{sum(d.characters for d in ss.docs):,}")

    actions = st.columns([1, 1, 1, 3])
    actions[0].button("Load sample", on_click=add_sample, width="stretch")
    actions[1].button("Re-index all", on_click=reindex_all, disabled=not ss.docs, width="stretch",
                      help="Re-split every document using the current passage size and overlap.")
    actions[2].button("Remove all", on_click=remove_all, disabled=not ss.docs, width="stretch")

    with st.expander("Add pasted text"):
        with st.form("paste_form", clear_on_submit=True):
            name = st.text_input("Title", placeholder="meeting_notes.txt")
            body = st.text_area("Text", height=160)
            if st.form_submit_button("Add to library"):
                if body.strip():
                    ingest_document(make_document(name.strip() or f"pasted_{len(ss.docs) + 1}.txt", "txt", [(None, body.strip())]))
                    st.rerun()
                else:
                    st.warning("Paste some text first.")

    with st.expander("Add a webpage from a URL"):
        with st.form("url_form", clear_on_submit=True):
            url = st.text_input("Webpage URL", placeholder="https://example.com/article")
            if st.form_submit_button("Fetch and add webpage"):
                try:
                    with st.spinner("Fetching webpage text..."):
                        doc = web_ingest.fetch_webpage(url)
                    if any(d.name == doc.name and d.characters == doc.characters for d in ss.docs):
                        st.info("This webpage is already in the library.")
                    else:
                        ingest_document(doc)
                        st.success(f"Added {doc.name}: {doc.chunks} passages indexed.")
                except IngestError as exc:
                    st.error(str(exc))

    if not ss.docs:
        st.info("The library is empty. Upload files from the sidebar, paste text above, or load the sample.")
        return

    table = pd.DataFrame(
        [
            {"Document": d.name, "Type": d.kind.upper(), "Pages": d.pages, "Passages": d.chunks,
             "Characters": d.characters, "Added": d.added}
            for d in ss.docs
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("#### Passage browser")
    names = {d.doc_id: d.name for d in ss.docs}
    doc_id = st.selectbox("Document", list(names), format_func=names.get)
    chunks = [c for c in ss.index.chunks if c.doc_id == doc_id]
    st.dataframe(
        pd.DataFrame(
            [{"Passage": n, "Page": c.page, "Section": c.section, "Characters": len(c.text), "Text": c.text}
             for n, c in enumerate(chunks, 1)]
        ),
        hide_index=True,
        width="stretch",
        column_config={"Text": st.column_config.TextColumn(width="large")},
    )
    st.button("Remove this document", on_click=remove_document, args=(doc_id,))


# --------------------------------------------------------------------------- image search view
@st.cache_data(ttl=900, show_spinner=False)
def cached_image_search(query: str, limit: int) -> list[dict]:
    return image_search.search_images(query, limit)


def view_images() -> None:
    st.markdown("#### Search web images")
    st.caption("Search Wikimedia Commons for openly licensed images. Review the licence and attribution before reuse.")
    with st.form("image_search_form"):
        query = st.text_input("Search", placeholder="e.g. Himalayan landscape, renewable energy, blue whale")
        limit = st.slider("Results", 4, 20, 12)
        submitted = st.form_submit_button("Search images", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Enter something to search for.")
        else:
            with st.spinner("Searching Wikimedia Commons..."):
                try:
                    st.session_state.image_results = cached_image_search(query, limit)
                    st.session_state.image_query = query.strip()
                except image_search.ImageSearchError as exc:
                    st.error(str(exc))

    results = st.session_state.get("image_results", [])
    if not results:
        st.info("Search for an image to see results here.")
        return
    st.caption(f"{len(results)} results for “{st.session_state.get('image_query', '')}”")
    for start in range(0, len(results), 3):
        cols = st.columns(3)
        for col, result in zip(cols, results[start : start + 3]):
            with col:
                st.image(result["thumbnail_url"], caption=result["title"], use_container_width=True)
                details = [result["license"] or "Licence not specified"]
                if result["artist"]:
                    details.append(f"By {result['artist']}")
                st.caption(" · ".join(details))
                st.link_button("Open source page", result["source_url"], use_container_width=True)
                key = "image_" + str(abs(hash(result["download_url"])))
                if key not in st.session_state.get("image_downloads", {}):
                    if st.button("Prepare download", key=f"prepare_{key}", use_container_width=True):
                        try:
                            with st.spinner("Preparing image..."):
                                data, mime, filename = image_search.download_image(result["download_url"])
                            st.session_state.setdefault("image_downloads", {})[key] = (data, mime, filename)
                            st.rerun()
                        except image_search.ImageSearchError as exc:
                            st.error(str(exc))
                prepared = st.session_state.get("image_downloads", {}).get(key)
                if prepared:
                    data, mime, filename = prepared
                    st.download_button("Download locally", data, filename, mime, key=f"download_{key}", use_container_width=True)


# --------------------------------------------------------------------------- related images
def related_images_for_message(message: dict) -> None:
    """Render related image results already attached to an answer."""
    results = message.get("images", [])
    if not results:
        return
    st.markdown("##### Related web images")
    st.caption("Images are searched from Wikimedia Commons. Check each source page before reuse.")
    for start in range(0, min(len(results), 6), 3):
        cols = st.columns(3)
        for col, result in zip(cols, results[start : start + 3]):
            with col:
                st.image(result["thumbnail_url"], caption=result["title"], use_container_width=True)
                st.caption(result.get("license") or "Licence not specified")
                st.link_button("Source", result["source_url"], use_container_width=True)
                key = "image_" + str(abs(hash(result["download_url"])))
                prepared = st.session_state.get("image_downloads", {}).get(key)
                if not prepared and st.button("Prepare download", key=f"related_prepare_{key}", use_container_width=True):
                    try:
                        with st.spinner("Preparing image..."):
                            data, mime, filename = image_search.download_image(result["download_url"])
                        st.session_state.setdefault("image_downloads", {})[key] = (data, mime, filename)
                        st.rerun()
                    except image_search.ImageSearchError as exc:
                        st.error(str(exc))
                prepared = st.session_state.get("image_downloads", {}).get(key)
                if prepared:
                    data, mime, filename = prepared
                    st.download_button("Download locally", data, filename, mime, key=f"related_download_{key}", use_container_width=True)


# --------------------------------------------------------------------------- inspector view
def probe_frame(hits: list, mode: str) -> pd.DataFrame:
    max_fused = st.session_state.index.max_fused(mode)
    return pd.DataFrame(
        [
            {
                "Rank": n,
                "Document": h["source"],
                "Page": h.get("page"),
                "Section": h.get("section") or "",
                "Relevance": min(1.0, h["score"] / max_fused),
                "BM25": h["scores"].get("bm25"),
                "TF-IDF": h["scores"].get("tfidf"),
                "Semantic": h["scores"].get("semantic"),
                "Passage": h["text"][:220] + ("..." if len(h["text"]) > 220 else ""),
            }
            for n, h in enumerate(hits, 1)
        ]
    )


def view_inspector(settings: dict) -> None:
    ss = st.session_state
    st.markdown("#### Test retrieval")
    st.caption("Runs the search with the current retrieval settings and shows how each ranker scored every passage. No API key is needed.")
    with st.form("probe_form"):
        query = st.text_input("Query", placeholder="What does reciprocal rank fusion do?")
        run = st.form_submit_button("Run retrieval", type="primary")
    if run and query.strip():
        started = time.perf_counter()
        hits = [hit_to_dict(h) for h in ss.index.search(query, settings["k"], settings["mode"], settings["diversity"])]
        ss.probe = {"query": query, "hits": hits, "ms": (time.perf_counter() - started) * 1000, "mode": settings["mode"]}
    probe = ss.probe
    if probe:
        m1, m2, m3 = st.columns(3)
        m1.metric("Passages returned", len(probe["hits"]))
        m2.metric("Search time", f"{probe['ms']:.1f} ms")
        m3.metric("Method", MODES[probe["mode"]].split(" (")[0])
        if probe["hits"]:
            frame = probe_frame(probe["hits"], probe["mode"])
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                column_config={
                    "Relevance": st.column_config.ProgressColumn("Relevance", min_value=0.0, max_value=1.0, format="%.2f"),
                    "BM25": st.column_config.NumberColumn(format="%.2f"),
                    "TF-IDF": st.column_config.NumberColumn(format="%.3f"),
                    "Semantic": st.column_config.NumberColumn(format="%.3f"),
                    "Passage": st.column_config.TextColumn(width="large"),
                },
            )
            st.bar_chart(frame.set_index("Rank")["Relevance"], height=200)
        else:
            st.info("No passage matched this query.")

    st.markdown("#### Last answered question")
    last = next((m for m in reversed(ss.messages) if m["role"] == "assistant" and m.get("trace")), None)
    if not last:
        st.caption("Ask a question in the Ask view to see its retrieval trace here.")
        return
    t = last["trace"]
    a, b, c, d = st.columns(4)
    a.metric("Retrieval", f"{t.get('retrieval_ms', 0):.0f} ms")
    b.metric("First token", f"{t['first_token_s']:.1f} s" if t.get("first_token_s") is not None else "n/a")
    c.metric("Total time", f"{t['total_s']:.1f} s" if t.get("total_s") is not None else "n/a")
    d.metric("Tokens out", t.get("completion_tokens") or "n/a")
    st.markdown(f"**Original question:** {t.get('original_query', '')}")
    if t.get("search_query") and t["search_query"] != t.get("original_query"):
        st.markdown(f"**Rewritten search query:** {t['search_query']}")
    cited = sum(1 for e in last["evidence"] if e.get("cited"))
    st.caption(f"{cited} of {len(last['evidence'])} retrieved passages were cited in the answer.")


# --------------------------------------------------------------------------- session view
def view_session() -> None:
    ss = st.session_state
    answers = [m for m in ss.messages if m["role"] == "assistant" and m.get("trace")]
    if not answers:
        st.info("No questions yet. Session statistics and export options appear after the first answer.")
        return

    def mean(key: str):
        vals = [m["trace"][key] for m in answers if m["trace"].get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    cited_rates = [
        sum(e.get("cited", False) for e in m["evidence"]) / len(m["evidence"]) for m in answers if m["evidence"]
    ]
    a, b, c, d = st.columns(4)
    a.metric("Questions", len(answers))
    r = mean("retrieval_ms")
    b.metric("Mean retrieval", f"{r:.0f} ms" if r is not None else "n/a")
    f = mean("first_token_s")
    c.metric("Mean first token", f"{f:.1f} s" if f is not None else "n/a")
    d.metric("Passages cited", f"{100 * sum(cited_rates) / len(cited_rates):.0f}%" if cited_rates else "n/a",
             help="Share of retrieved passages that the answers actually cited.")

    st.markdown("#### Question log")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Question": m["trace"].get("original_query", ""),
                    "Passages": m["trace"].get("passages", 0),
                    "Cited": sum(e.get("cited", False) for e in m["evidence"]),
                    "Retrieval (ms)": round(m["trace"].get("retrieval_ms", 0)),
                    "Total (s)": round(m["trace"]["total_s"], 2) if m["trace"].get("total_s") is not None else None,
                    "Model": m["trace"].get("model"),
                }
                for m in answers
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("#### Export")
    e1, e2, _ = st.columns([1, 1, 3])
    e1.download_button("Download as Markdown", conversation_markdown(), "meridian_conversation.md", "text/markdown", width="stretch")
    e2.download_button(
        "Download as JSON",
        json.dumps([{k: v for k, v in m.items() if k != "error"} for m in ss.messages], indent=2, default=str),
        "meridian_conversation.json",
        "application/json",
        width="stretch",
    )


# --------------------------------------------------------------------------- main
def main() -> None:
    init_state()
    ui.load_css()
    settings = sidebar()
    ss = st.session_state
    ui.header(ss.get("model") if ss.client else None, len(ss.docs), len(ss.index.chunks))

    view = st.segmented_control("View", VIEWS, key="view", label_visibility="collapsed") or "Ask"
    if view == "Ask":
        view_ask(settings)
    elif view == "Information":
        view_information(settings)
    elif view == "Library":
        view_library()
    elif view == "Inspector":
        view_inspector(settings)
    elif view == "Images":
        view_images()
    else:
        view_session()


main()
