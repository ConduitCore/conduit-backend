# Conduit-Core demo

Moodle-py (fetch) -> PDFs -> RAG-Engine (ChromaDB) -> Gemini (answer + citations)

Dependencies are managed with [uv](https://docs.astral.sh/uv/); Moodle-py and
RAG-Engine are git submodules under `libs/`, installed as editable packages.

## Setup
```bash
git clone --recurse-submodules <this-repo-url> conduit-demo
cd conduit-demo
# (already cloned without submodules?  git submodule update --init --recursive)

uv sync                    # creates .venv, installs everything from uv.lock
cp .env.example .env       # fill MOODLE_URL, MOODLE_TOKEN, GEMINI_API_KEY
                           # Windows (cmd): copy .env.example .env   |  PowerShell: Copy-Item .env.example .env
```

## Download size
About 0.5 GB of packages on Windows/macOS (about 3.4 GB on Linux, because of PyTorch's GPU libraries)
plus about 130 MB for the embedding model, downloaded once on the first question.

## Run
```bash
uv run python sync_moodle.py     # pulls courses/assignments/PDFs into data/
uv run streamlit run app.py      # web demo (has a Sync button too)
# or: uv run python chat.py      # terminal demo
```
First question after a sync builds the index (downloads the bge-small
embedding model once, then works offline).

## Tests
```bash
uv run pytest        # 64 tests, offline: Moodle, RAG-Engine and Gemini are mocked
```

## Quality report (check every pipeline step, then have an LLM write the review)
```bash
uv run python -m quality.run_quality                      # offline dry run (mock Moodle, no Gemini)
uv run python -m quality.run_quality --live               # real Moodle + embeddings + Gemini
uv run python -m quality.run_quality --live --golden my_questions.json   # add your own questions
```
Each run writes `quality/reports/quality_run_<mode>_<time>.md`. The file starts with
a ready-made prompt for an LLM, followed by the evidence (per-stage check results,
metrics, samples, Q&A transcripts). Paste the **whole file** into any LLM to get the report.

Stages checked: 1 Moodle fetch, 2 summary text, 3 PDFs, 4 chunks, 5 retrieval
(hit@5, MRR), 6 prompt, 7 Gemini answers (facts, citations, abstention, invented dates).
Questions are auto-generated from your real assignments; `--golden` takes a JSON list of
`{"id","kind":"answerable|unanswerable","question","evidence":[...],"answer_contains":[...]}`.
Free-tier Gemini: `--delay` (default 4 s) spaces out calls; `--max-questions` caps the count.

## Updating the submodules
```bash
git submodule update --remote --merge     # pull latest Moodle-py / RAG-Engine
git add libs && git commit -m "bump submodules"
```
Re-sync wipes data/ and chroma_db/ so the index is always rebuilt cleanly.
