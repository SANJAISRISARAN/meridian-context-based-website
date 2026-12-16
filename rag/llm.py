"""Groq integration: model discovery, query rewriting, grounded prompting, streaming."""
from __future__ import annotations

import re
import time
from typing import Iterator

from .index import Hit

BANNED_KEYWORDS = ("whisper", "vision", "guard", "safeguard", "tts", "playai", "orpheus", "embed")
PREFERRED = ("llama-3.3-70b", "gpt-oss-120b", "qwen", "gpt-oss-20b", "llama-3.1-8b")

STYLES = {
    "Concise": "Answer in at most five sentences. Lead with the direct answer.",
    "Balanced": "Answer in a short, well-organised response. Use a brief list only when the content is a list.",
    "Detailed": "Give a thorough, structured answer with short headed sections and bullet points where useful.",
}

SYSTEM_PROMPT = """You are a careful document analyst working inside a retrieval system.

Rules:
1. Use only the numbered context passages supplied with the question. Do not use outside knowledge.
2. Cite every claim with the passage number in square brackets, for example [1] or [2][3]. Cite only passages you actually used.
3. If the passages do not contain enough information, say so plainly and state what is missing. Do not guess.
4. If passages disagree, report the disagreement and cite both.
5. Write in a professional, neutral tone. Do not use emojis.
6. {style}"""


def make_client(api_key: str):
    from groq import Groq

    return Groq(api_key=api_key, timeout=60.0, max_retries=2)


def list_models(client) -> list[str]:
    """Conversational models available to this key, best candidates first."""
    ids = [m.id for m in client.models.list().data]
    text_models = [m for m in ids if not any(k in m.lower() for k in BANNED_KEYWORDS)] or ids
    if not text_models:
        raise ValueError("No compatible text models are available for this key.")

    def rank(model_id: str) -> tuple[int, str]:
        for i, key in enumerate(PREFERRED):
            if key in model_id.lower():
                return (i, model_id)
        return (len(PREFERRED), model_id)

    return sorted(text_models, key=rank)


def friendly_error(exc: Exception) -> str:
    name = exc.__class__.__name__
    status = getattr(exc, "status_code", None)
    if name == "AuthenticationError" or status == 401:
        return "The API key was rejected. Check that it is correct and active."
    if name == "RateLimitError" or status == 429:
        return "The rate limit was reached. Wait a moment and retry, or choose a smaller model."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "The Groq API could not be reached. Check the network connection and retry."
    if status == 413 or "context" in str(exc).lower() and "length" in str(exc).lower():
        return "The request was too large for this model. Lower the passage count or pick a larger-context model."
    if status == 404 or name == "NotFoundError":
        return "The selected model is not available for this key. Choose another model."
    return f"The request failed ({name}): {str(exc)[:200]}"


def rewrite_query(client, model: str, question: str, history: list[dict]) -> str:
    """Turn a follow-up into a standalone search query. Falls back to the original on any failure."""
    recent = [m for m in history if m["role"] in ("user", "assistant")][-4:]
    if not recent:
        return question
    transcript = "\n".join(f"{m['role'].title()}: {m['content'][:400]}" for m in recent)
    try:
        out = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=80,
            messages=[
                {
                    "role": "system",
                    "content": "Rewrite the final user question as one standalone search query, resolving pronouns "
                    "and references using the conversation. Output only the query, nothing else.",
                },
                {"role": "user", "content": f"{transcript}\n\nFinal question: {question}"},
            ],
        )
        text = (out.choices[0].message.content or "").strip().strip('"')
        return text if 3 <= len(text) <= 300 else question
    except Exception:
        return question


def build_messages(question: str, hits: list[Hit], history: list[dict], style: str, turns: int = 6) -> list[dict]:
    blocks = []
    for n, h in enumerate(hits, 1):
        meta = h.chunk.label + (f", section: {h.chunk.section}" if h.chunk.section else "")
        blocks.append(f"[{n}] ({meta})\n{h.chunk.text}")
    context = "\n\n".join(blocks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(style=STYLES[style])}]
    for m in [m for m in history if m["role"] in ("user", "assistant")][-turns:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": f"Context passages:\n\n{context}\n\nQuestion: {question}"})
    return messages


def stream_answer(client, model: str, messages: list[dict], temperature: float, max_tokens: int, meta: dict) -> Iterator[str]:
    """Yield text deltas. Fills `meta` with latency, token usage and finish reason."""
    started = time.perf_counter()
    first = None
    stream = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, stream=True
    )
    for chunk in stream:
        usage = getattr(getattr(chunk, "x_groq", None), "usage", None)
        if usage is not None:
            meta["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
            meta["completion_tokens"] = getattr(usage, "completion_tokens", None)
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason:
            meta["finish_reason"] = choice.finish_reason
        delta = choice.delta.content
        if delta:
            if first is None:
                first = time.perf_counter() - started
            yield delta
    meta["first_token_s"] = first
    meta["total_s"] = time.perf_counter() - started


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)}


def badge_citations(answer: str) -> str:
    """Render [n] markers as inline badges using Streamlit's markdown badge syntax."""
    return re.sub(r"\[(\d{1,2})\]", r":blue-badge[\1]", answer)


def sentence_transformer_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Optional dense embedder. Returns None when sentence-transformers is not installed."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    model = SentenceTransformer(model_name)

    def embed(texts: list[str]):
        return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    return embed
