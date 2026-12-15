"""Glue: RAG-Engine retrieval + Gemini reasoning."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("RAG_ENGINE_DATA_DIR", str(ROOT / "data"))
os.environ.setdefault("RAG_ENGINE_CHROMA_DIR", str(ROOT / "chroma_db"))

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from prompting import SYSTEM, build_prompt  # noqa: E402,F401
from rag_engine import RAGPipeline  # noqa: E402

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_pipeline = None
_client = None


def reset_index():
    """Call after a new Moodle sync so the index is rebuilt."""
    global _pipeline
    _pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()  # indexes data/ on first run, reuses chroma_db after
    return _pipeline


def retrieve(query: str) -> list[dict]:
    hits = get_pipeline().retrieve(query)
    return [
        {
            "text": h.node.get_content(),
            "score": h.score,
            "file": h.node.metadata.get("file_name", "?"),
            "page": h.node.metadata.get("page_number", "?"),
        }
        for h in hits
    ]


def ask(question: str, history: list[tuple[str, str]] | None = None):
    """Returns (answer, sources). history = [(role, text), ...] for follow-ups."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    sources = retrieve(question)
    prompt = build_prompt(question, sources, history)
    resp = _client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2),
    )
    return resp.text, sources
