# agent.md — guide for AI coding agents working on this repo

## What this project is
A **local demo** of the Conduit-Core "Agentic AI Assistant" (SY minor project, MIT-AOE).
It answers student questions about their Moodle courses with cited, grounded answers.

    Moodle-py (fetch) -> PDFs in data/ -> RAG-Engine (ChromaDB, bge-small) -> top-5 passages -> Gemini -> answer + [n] citations

It is deliberately small. The project report describes a much larger design (Gmail/Drive/
Calendar, RBAC, BM25 + reranker, OCR/VLM, dashboard). **None of that is built.** Never write
code, docs or comments that claim or imply those features exist.

## Layout
    sync_moodle.py   Moodle -> PDFs. fetch_raw() (network) and write_data() (disk) are separate; sync() = both
    core.py          RAG-Engine retrieval + Gemini call. retrieve(), ask(), reset_index()
    prompting.py     SYSTEM prompt + build_prompt() (import-light on purpose, no heavy deps)
    app.py           Streamlit UI (sync button, chat, sources expander)
    chat.py          Terminal chat (runs a loop at import; never import it)
    quality/         Stage-by-stage quality harness (checks.py, golden.py, offline.py, report.py, run_quality.py)
    tests/           pytest suite, fully offline
    libs/Moodle-py   git submodule (separate repo)
    libs/RAG-Engine  git submodule (separate repo)
    data/ chroma_db/ quality/reports/   generated, git-ignored

## Commands (uv only; do not use pip or requirements.txt)
    uv sync                                   # install; submodules must be checked out first
    uv run pytest                             # all tests, offline, < 2 s
    uv run python sync_moodle.py [--no-files] # pull Moodle data into data/
    uv run streamlit run app.py               # web demo
    uv run python chat.py                     # terminal demo
    uv run python -m quality.run_quality          # offline dry run, writes quality/reports/*.md
    uv run python -m quality.run_quality --live   # real Moodle + embeddings + Gemini

Setup needs `.env` (copy `.env.example`): `MOODLE_URL`, `MOODLE_TOKEN`, `GEMINI_API_KEY`,
optional `GEMINI_MODEL` (default `gemini-2.5-flash`). **Never commit `.env` or print its values.**

## Rules for changes
- **Run `uv run pytest` before finishing.** Add or update tests with every behaviour change.
- Tests must stay offline and mocked: no real Moodle, Hugging Face or Gemini calls.
  `tests/conftest.py` sets dummy env vars and replaces `rag_engine` with a stub.
- Keep `prompting.py` free of heavy imports so the quality harness and tests stay fast.
- `libs/*` are other repos. Do not edit them from here. If a fix belongs there, change it in
  that repo, then bump the submodule pointer (`git submodule update --remote --merge`; commit `libs`).
- Prefer small changes. This is a demo: no new frameworks, services or hosting. It runs locally.
- Keep answers grounded: the system prompt must keep the "answer only from context, cite [n],
  say you could not find it" rules. Do not loosen them to make answers look fuller.

## Gotchas
- `moodlepy` reads `MOODLE_URL`/`MOODLE_TOKEN` **at import time**. Call `load_dotenv()` before importing it
  (sync_moodle.py already does). Importing it without those env vars raises KeyError.
- RAG-Engine only reads **PDFs**. Moodle JSON is converted to PDF text in `build_course_text()` + `write_pdf()`.
- RAG-Engine defaults: `RAGPipeline()` with no path reuses a non-empty `chroma_db/`; `ingest_path()` **appends**
  (duplicates if repeated). So `write_data()` deletes `data/` and `chroma_db/` and the index rebuilds on next use.
  After a sync in the same process call `core.reset_index()`.
- `fetch_raw()` runs before anything is deleted, so a failed Moodle call must never wipe existing data. Keep it that way.
- All times are shown in IST (`fmt_ts`). Moodle `duedate == 0` means "no due date".
- Limits in `sync_moodle.py`: 10 PDFs per course, 25 MB each. `write_pdf` is Latin-1 only (other scripts become `?`).
- The Gemini model name may be retired; change `GEMINI_MODEL` rather than editing code.
- Gemini free tier is rate-limited; the quality run spaces calls with `--delay`.

## Quality harness (quality/)
Seven stages, each with numbered checks (e.g. `4.8`): 1 Moodle fetch, 2 summary text, 3 PDFs, 4 chunks,
5 retrieval, 6 prompt, 7 Gemini answers. Output is one markdown file: an LLM prompt first, evidence after.
- **Offline mode** uses mock Moodle data and a TF-IDF stand-in for the embedding retriever, and skips Gemini.
  Its retrieval numbers say nothing about the real model. Always say so when reporting offline results.
- **Live mode** uses the real stack. Golden questions are auto-generated from the fetched assignments plus
  unanswerable ones; extra questions via `--golden file.json`.
- When adding a check: put it in `quality/checks.py`, give it a stable ID, severity `major` or `minor`,
  and add one passing and one failing test in `tests/test_quality_checks.py`.

## Known limitations (be honest about these)
- Only Moodle courses, assignments, course outlines and attached PDFs are indexed.
- Dense retrieval only (no BM25, no reranker); no login or roles; no scanned-PDF OCR.
- Follow-up questions retrieve on the latest question only (history goes to Gemini, not to retrieval).
- Relevance score alone is not a reliable "no answer" signal; abstention relies on the system prompt.
