"""Presentation helpers: stylesheet loading, header, and evidence cards. All dynamic text is escaped."""
from __future__ import annotations

import html
import re
from pathlib import Path

import streamlit as st

from rag.text import stem

CSS_PATH = Path(__file__).parent / "assets" / "style.css"
RANK_LABELS = {"bm25": "BM25", "tfidf": "TF-IDF", "semantic": "Semantic"}


def load_css() -> None:
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def header(model: str | None, documents: int, passages: int) -> None:
    status = "ok" if model else ""
    model_text = html.escape(model) if model else "Not connected"
    st.markdown(
        f"""
        <div class="mer-header">
          <div>
            <div class="mer-title">Meridian</div>
            <div class="mer-sub">Grounded answers from your documents, with the evidence beside every claim.</div>
          </div>
          <div class="mer-chips">
            <span class="chip {status}"><i></i>{model_text}</span>
            <span class="chip"><b>{documents}</b> documents</span>
            <span class="chip"><b>{passages}</b> passages indexed</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_heading(text: str) -> None:
    st.markdown(f'<div class="side-h">{html.escape(text)}</div>', unsafe_allow_html=True)


def highlight(text: str, terms: set[str]) -> str:
    """Escape text and wrap words whose stem matches a query term in <mark>."""
    if not terms:
        return html.escape(text)
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        out.append(html.escape(text[last : m.start()]))
        word = m.group(0)
        out.append(f"<mark>{html.escape(word)}</mark>" if stem(word) in terms else html.escape(word))
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def evidence_card(n: int, ev: dict, terms: set[str], max_fused: float) -> str:
    pct = max(4, min(100, round(100 * ev["score"] / max_fused))) if max_fused else 0
    label = ev["source"] + (f", page {ev['page']}" if ev.get("page") else "")
    section = f'<div class="ev-section">{html.escape(ev["section"])}</div>' if ev.get("section") else ""
    cited = '<span class="ev-tag">Cited</span>' if ev.get("cited") else ""
    ranks = "".join(
        f'<span>{RANK_LABELS.get(k, k)} rank <b>{v}</b></span>' for k, v in ev.get("ranks", {}).items()
    )
    return (
        f'<div class="ev {"cited" if ev.get("cited") else ""}">'
        f'<div class="ev-head"><span class="ev-n">{n}</span>'
        f'<span class="ev-src" title="{html.escape(label)}">{html.escape(label)}</span>{cited}</div>'
        f"{section}"
        f'<div class="ev-bar"><span style="width:{pct}%"></span></div>'
        f'<div class="ev-text">{highlight(ev["text"], terms)}</div>'
        f'<div class="ev-foot">{ranks}</div></div>'
    )


def evidence_panel(evidence: list[dict], terms: set[str], max_fused: float, subtitle: str) -> None:
    st.markdown(
        f'<div class="ev-panel-title">Evidence</div><div class="ev-panel-sub">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )
    if not evidence:
        st.markdown(
            '<div class="ev-empty">Retrieved passages appear here, with the words that matched your question '
            "highlighted. Passages the answer cites are marked.</div>",
            unsafe_allow_html=True,
        )
        return
    st.markdown("".join(evidence_card(i, e, terms, max_fused) for i, e in enumerate(evidence, 1)), unsafe_allow_html=True)


def onboarding(steps: list[tuple[bool, str, str]]) -> None:
    rows = "".join(
        f'<div class="step {"done" if done else ""}"><div class="step-state">{"Complete" if done else "Pending"}</div>'
        f'<div><div class="step-title">{html.escape(title)}</div><div class="step-text">{html.escape(text)}</div></div></div>'
        for done, title, text in steps
    )
    st.markdown(rows, unsafe_allow_html=True)
