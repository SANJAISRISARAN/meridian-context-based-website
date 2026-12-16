"""Tokenisation helpers shared by the index and the interface."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below between
    both but by can could did do does doing down during each few for from further had has have having he her here
    hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other
    our out over own same she should so some such than that the their them then there these they this those through
    to too under until up very was we were what when where which while who whom why will with would you your""".split()
)

_WORD = re.compile(r"[A-Za-z0-9]+(?:'[a-z]+)?")


def stem(word: str) -> str:
    """Light suffix stripper: consistent across index and query, not linguistically exact."""
    w = word.lower()
    if len(w) <= 3:
        return w
    for suffix in ("ingly", "edly", "ing", "ed", "ies", "es", "ly", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            if suffix == "s" and w.endswith("ss"):
                continue
            w = w[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, stem."""
    out = []
    for raw in _WORD.findall(text):
        t = raw.lower().split("'")[0]
        if t and t not in STOPWORDS:
            out.append(stem(t))
    return out
