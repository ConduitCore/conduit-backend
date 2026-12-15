"""Shared test setup. Everything is mocked: no Moodle, no model download, no Gemini."""
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# moodlepy reads these at import time
os.environ.setdefault("MOODLE_URL", "http://moodle.test/webservice/rest/server.php")
os.environ.setdefault("MOODLE_TOKEN", "test-token")
os.environ.setdefault("GEMINI_API_KEY", "test-key")

# fallback if the submodule isn't installed into the venv
sys.path.insert(0, str(ROOT / "libs" / "Moodle-py" / "src"))
sys.path.insert(0, str(ROOT))

# Replace the heavy RAG-Engine (llama-index, torch, chroma) with a stub so the
# suite is fast and runs offline. Tests that need hits set FakePipeline.hits.
fake_rag = types.ModuleType("rag_engine")


class FakePipeline:
    hits = []
    created = 0

    def __init__(self, *a, **k):
        FakePipeline.created += 1

    def retrieve(self, query):
        self.last_query = query
        return list(FakePipeline.hits)


fake_rag.RAGPipeline = FakePipeline
sys.modules["rag_engine"] = fake_rag
