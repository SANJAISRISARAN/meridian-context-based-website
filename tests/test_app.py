"""Headless end-to-end test of the Streamlit app with a mocked Groq client."""
import pathlib
import sys
from types import SimpleNamespace as NS

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

from rag import llm

ANSWER = "Hybrid retrieval merges rankers using reciprocal rank fusion [1]. Passages that rank well in several lists are likely relevant [1][2]."


class FakeClient:
    def __init__(self):
        self.models = NS(list=lambda: NS(data=[NS(id="whisper-large-v3"), NS(id="llama-3.1-8b-instant"), NS(id="llama-3.3-70b-versatile")]))
        self.chat = NS(completions=NS(create=self._create))
        self.calls = []

    def _create(self, **kw):
        self.calls.append(kw)
        if not kw.get("stream"):
            return NS(choices=[NS(message=NS(content="hybrid retrieval benefits"))])
        words = ANSWER.split(" ")
        def gen():
            for i, w in enumerate(words):
                last = i == len(words) - 1
                yield NS(choices=[NS(delta=NS(content=w + ("" if last else " ")), finish_reason="stop" if last else None)],
                         x_groq=NS(usage=NS(prompt_tokens=300, completion_tokens=40)) if last else None)
        return gen()


def make_app(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(llm, "make_client", lambda key: fake)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    return at, fake


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_full_flow(monkeypatch):
    at, fake = make_app(monkeypatch)
    at.run()
    assert not at.exception
    # not connected: chat input disabled, onboarding visible
    assert at.chat_input[0].disabled

    at.text_input(key="key_input").set_value("gsk_test").run()
    button(at, "Connect to Groq").click().run()
    assert not at.exception
    assert at.session_state["model"] == "llama-3.3-70b-versatile"   # whisper filtered, preferred model first
    assert "whisper-large-v3" not in at.session_state["models"]

    button(at, "Load the sample document").click().run()
    assert not at.exception and len(at.session_state["docs"]) == 1
    assert len(at.session_state["index"].chunks) >= 6

    at.chat_input[0].set_value("Why does hybrid retrieval outperform keyword search alone?").run()
    assert not at.exception, at.exception
    msgs = at.session_state["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    a = msgs[1]
    assert a["content"] == ANSWER
    assert len(a["evidence"]) == 5
    assert a["evidence"][0]["cited"] and a["evidence"][1]["cited"] and not a["evidence"][2]["cited"]
    assert a["evidence"][0]["section"] == "Hybrid retrieval and rank fusion"
    assert a["trace"]["completion_tokens"] == 40 and a["trace"]["retrieval_ms"] >= 0

    # grounded prompt reached the model with numbered passages
    gen_call = [c for c in fake.calls if c.get("stream")][0]
    assert "[1] (rag_primer.md" in gen_call["messages"][-1]["content"]
    assert "Do not use emojis" in gen_call["messages"][0]["content"]

    # follow-up triggers query rewriting
    at.chat_input[0].set_value("How is that different from MMR?").run()
    assert not at.exception
    assert at.session_state["messages"][-1]["trace"]["search_query"] == "hybrid retrieval benefits"

    # other views render without error
    for view in ("Library", "Inspector", "Session"):
        at.session_state["view"] = view
        at.run()
        assert not at.exception, (view, at.exception)


def test_inspector_works_without_key(monkeypatch):
    at, _ = make_app(monkeypatch)
    at.run()
    button(at, "Load the sample document").click().run()
    at.session_state["view"] = "Inspector"
    at.run()
    at.text_input[0].set_value("reciprocal rank fusion")
    [b for b in at.button if b.label == "Run retrieval"][0].click().run()
    assert not at.exception
    probe = at.session_state["probe"]
    assert probe["hits"] and probe["hits"][0]["section"] == "Hybrid retrieval and rank fusion"


def test_bad_key_shows_friendly_error(monkeypatch):
    at, _ = make_app(monkeypatch)
    class AuthenticationError(Exception):
        status_code = 401
    def boom(key):
        raise AuthenticationError("bad")
    monkeypatch.setattr(llm, "make_client", boom)
    at.run()
    at.text_input(key="key_input").set_value("nope").run()
    button(at, "Connect to Groq").click().run()
    assert not at.exception
    assert "rejected" in at.error[0].value
