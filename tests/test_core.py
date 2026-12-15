from types import SimpleNamespace

import pytest

import core
from conftest import FakePipeline


def hit(text, file="1_DS__course_summary.pdf", page=1, score=0.8):
    node = SimpleNamespace(get_content=lambda: text,
                           metadata={"file_name": file, "page_number": page})
    return SimpleNamespace(node=node, score=score)


class FakeGemini:
    def __init__(self, reply="Due 11 Dec [1]"):
        self.calls = []
        self.models = self
        self.reply = reply

    def generate_content(self, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, prompt=contents, config=config))
        return SimpleNamespace(text=self.reply)


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    FakePipeline.hits, FakePipeline.created = [], 0
    monkeypatch.setattr(core, "_pipeline", None)
    monkeypatch.setattr(core, "_client", None)


@pytest.fixture
def gemini(monkeypatch):
    g = FakeGemini()
    monkeypatch.setattr(core, "_client", g)
    return g


def test_retrieve_maps_hits_to_dicts():
    FakePipeline.hits = [hit("Assignment 2 due 11 Dec", page=3, score=0.91)]
    assert core.retrieve("when is assignment 2 due") == [
        {"text": "Assignment 2 due 11 Dec", "score": 0.91,
         "file": "1_DS__course_summary.pdf", "page": 3}
    ]


def test_retrieve_handles_missing_metadata():
    node = SimpleNamespace(get_content=lambda: "x", metadata={})
    FakePipeline.hits = [SimpleNamespace(node=node, score=0.1)]
    r = core.retrieve("q")[0]
    assert r["file"] == "?" and r["page"] == "?"


def test_pipeline_is_built_once_and_reset_rebuilds():
    core.retrieve("a")
    core.retrieve("b")
    assert FakePipeline.created == 1
    core.reset_index()
    core.retrieve("c")
    assert FakePipeline.created == 2


def test_ask_returns_answer_and_sources(gemini):
    FakePipeline.hits = [hit("Assignment 2 due 11 Dec 2026")]
    answer, sources = core.ask("When is assignment 2 due?")
    assert answer == "Due 11 Dec [1]"
    assert sources[0]["text"] == "Assignment 2 due 11 Dec 2026"


def test_prompt_has_numbered_context_question_and_date(gemini):
    FakePipeline.hits = [hit("first passage", file="a.pdf", page=2), hit("second passage", file="b.pdf")]
    core.ask("my question")
    prompt = gemini.calls[0].prompt
    assert "[1] (file: a.pdf, page 2)\nfirst passage" in prompt
    assert "[2] (file: b.pdf, page 1)\nsecond passage" in prompt
    assert "QUESTION: my question" in prompt
    assert "Today is " in prompt


def test_uses_grounding_system_prompt_and_configured_model(gemini):
    core.ask("q")
    call = gemini.calls[0]
    assert call.model == core.MODEL
    assert call.config.system_instruction == core.SYSTEM
    assert "Answer ONLY from the numbered context" in core.SYSTEM
    assert call.config.temperature == 0.2


def test_history_is_included_but_capped_to_last_six_messages(gemini):
    history = [("Student" if i % 2 == 0 else "Assistant", f"msg{i}") for i in range(10)]
    core.ask("follow up", history)
    prompt = gemini.calls[0].prompt
    assert "msg9" in prompt and "msg4" in prompt
    assert "msg3" not in prompt and "msg0" not in prompt


def test_works_with_no_history_and_no_hits(gemini):
    answer, sources = core.ask("anything")
    assert sources == []
    assert answer  # Gemini still gets called; the system prompt tells it to say "not found"


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(KeyError):
        core.ask("q")
